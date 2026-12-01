using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OpenCvSharp.XImgProc;

namespace OnnxEngine
{
    /// <summary>
    /// YOLO ONNX 实例分割推理提供者。
    /// 支持 YOLOv8-seg 等实例分割模型的 ONNX 推理。
    /// bbox 解析（阈值过滤、LetterBox 逆变换、外部 NMS）由基类 <see cref="YoloOnnxBboxInferencer"/> 完成，
    /// 本类只负责 mask 处理：重写 <see cref="PostProcess"/> 提取 proto 暂存到私有字段，
    /// 重写 <see cref="ConstructResults"/>/<see cref="ConstructResult"/>，在单个检测构造时解码 mask
    /// 并计算轮廓特征与派生指标
    /// （对应 ultralytics SegmentPredictor：postprocess 提取 protos → super().postprocess → construct_results 消费 protos）。
    /// </summary>
    public class YoloOnnxSegmentInferencer : YoloOnnxBboxInferencer
    {
        // 逐图 proto 输出（standard/nms 路径；end2end 无 proto）与 batch 槽位索引，
        // PostProcess 提取暂存，ConstructResult 单个检测 mask 解码时使用
        // （对应 ultralytics SegmentPredictor.postprocess 提取 protos 的结构）
        private DenseTensor<float> _proto;
        private int _protoH, _protoW, _maskCoeffCount;
        private int _batchIndex;

        // 本次 Run 是否把分割限制在检测框内（默认开启，与既有行为一致）
        private bool _clipSegmentToBbox = true;

        /// <summary>
        /// 运行实例分割推理。<paramref name="clipSegmentToBbox"/> 为 true 时，
        /// 掩码在检测框外清零，轮廓再裁到检测框内；为 false 时按整图解码掩码，轮廓可超出检测框。
        /// <paramref name="slice"/> 优先于模型 metadata 的 slice 参数；两边都没有则整图推理。
        /// </summary>
        public List<List<Detection>> Run(List<Mat> inputMats,
            float scoreThreshold, float iouThreshold, bool clipSegmentToBbox, CancellationToken ct,
            SliceOptions slice = null)
        {
            _clipSegmentToBbox = clipSegmentToBbox;
            var resolved = ResolveSliceOptions(slice);
            if (resolved == null)
                return RunFullImage(inputMats, scoreThreshold, iouThreshold, ct);

            return RunSlicedSegment(inputMats, scoreThreshold, iouThreshold, resolved, ct);
        }

        /// <summary>
        /// 切片实例分割：各切片完整解码 mask → 轮廓平移回原图 → 逐类 Greedy-NMM + 轮廓并集 → 重算指标。
        /// </summary>
        private List<List<Detection>> RunSlicedSegment(
            List<Mat> inputMats, float scoreThreshold, float iouThreshold,
            SliceOptions options, CancellationToken ct)
        {
            var (sliceW, sliceH) = ResolveSliceSize(options);
            float sliceScore = Math.Min(options.SliceScoreThreshold, scoreThreshold);
            var allResults = new List<List<Detection>>(inputMats.Count);

            foreach (var src in inputMats)
            {
                ct.ThrowIfCancellationRequested();
                int oriH = src.Height;
                int oriW = src.Width;
                var windows = SliceOps.GetSahiSlices(
                    oriW, oriH, sliceW, sliceH,
                    options.OverlapWidthRatio, options.OverlapHeightRatio);

                if (windows.Count == 0)
                {
                    allResults.Add(new List<Detection>());
                    continue;
                }

                var crops = new List<Mat>(windows.Count);
                try
                {
                    foreach (var w in windows)
                        crops.Add(new Mat(src, new Rect(w.XMin, w.YMin, w.Width, w.Height)));

                    // 整图路径（不含切片），避免 metadata.slice 再次触发切片
                    var cropResults = RunFullImage(crops, sliceScore, iouThreshold, ct);

                    var shifted = new List<SegmentDetection>();
                    for (int i = 0; i < cropResults.Count; i++)
                    {
                        int ox = windows[i].XMin;
                        int oy = windows[i].YMin;
                        foreach (var det in cropResults[i])
                        {
                            if (!(det is SegmentDetection seg))
                                continue;

                            var contour = seg.MaskContour;
                            List<Point2f> shiftedContour = null;
                            if (contour != null)
                            {
                                shiftedContour = new List<Point2f>(contour.Count);
                                foreach (var p in contour)
                                    shiftedContour.Add(new Point2f(p.X + ox, p.Y + oy));
                            }

                            shifted.Add(new SegmentDetection
                            {
                                ClassId = seg.ClassId,
                                ClassName = seg.ClassName,
                                Confidence = seg.Confidence,
                                X = seg.X + ox,
                                Y = seg.Y + oy,
                                Width = seg.Width,
                                Height = seg.Height,
                                MaskContour = shiftedContour
                            });
                        }
                    }

                    var merged = SliceOps.MergeSegmentDetections(
                        shifted, options.MatchThreshold, options.MatchMetric);

                    using var grayBuf = new Mat();
                    Mat gray = ToGray(src, grayBuf);
                    var final = new List<Detection>();
                    foreach (var seg in merged)
                    {
                        if (seg.Confidence < scoreThreshold)
                            continue;
                        if (seg.MaskContour == null || seg.MaskContour.Count < 3)
                            continue;

                        // 在原图上重算周长、轮廓特征与灰度
                        var pts = seg.MaskContour.ToArray();
                        seg.PerimeterPixels = Cv2.ArcLength(pts, true);

                        int bx = Math.Max(0, (int)Math.Floor(seg.X));
                        int by = Math.Max(0, (int)Math.Floor(seg.Y));
                        int bw = Math.Max(1, (int)Math.Ceiling(seg.X + seg.Width) - bx);
                        int bh = Math.Max(1, (int)Math.Ceiling(seg.Y + seg.Height) - by);
                        bw = Math.Min(bw, src.Width - bx);
                        bh = Math.Min(bh, src.Height - by);

                        Mat localMask = null;
                        Point2f offset = new Point2f(bx, by);
                        if (bw > 0 && bh > 0)
                        {
                            localMask = new Mat(bh, bw, MatType.CV_8UC1, Scalar.All(0));
                            var localPts = seg.MaskContour.Select(p => new OpenCvSharp.Point(
                                (int)Math.Round(p.X - bx), (int)Math.Round(p.Y - by))).ToArray();
                            Cv2.FillPoly(localMask, new[] { localPts }, Scalar.White);
                        }

                        try
                        {
                            ComputeContourFeatures(seg, seg.MaskContour, localMask, offset);
                            ComputeContourGrayStats(seg, gray);
                            final.Add(seg);
                        }
                        finally
                        {
                            localMask?.Dispose();
                        }
                    }

                    allResults.Add(final);
                }
                finally
                {
                    foreach (var c in crops)
                        c?.Dispose();
                }
            }

            return allResults;
        }

        /// <summary>
        /// 后处理：先提取 proto 暂存到本类私有字段（end2end 无 proto 输出），
        /// 再将 mask 系数个数作为 extraCount 传给基类（基类用于类别数推断与附加列守卫），
        /// 由基类完成 bbox 解析 + NMS + ConstructResults（虚分发到本类重写，读取上述私有字段）。
        /// </summary>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            // 提取 proto 暂存到本类私有字段（标准/内置 NMS 路径的第 2 个输出；
            // fp16 输出已由基类 batch 级转换为 float）
            if (_modelMetadata?.End2End != true && outputs.Count >= 2)
            {
                _proto = outputs[1];
                var dims = _proto.Dimensions;
                _maskCoeffCount = (int)dims[1];
                _protoH = (int)dims[2];
                _protoW = (int)dims[3];
            }
            else
            {
                _proto = null;
                _maskCoeffCount = _protoH = _protoW = 0;
            }

            _batchIndex = batchIndex;

            try
            {
                // 基类完成 bbox 解析 + NMS + ConstructResults（虚分发到本类重写，读取上述私有字段）；
                // extraCount 传入 mask 系数个数，供基类类别数推断与附加列读取守卫
                return base.PostProcess(outputs, lbParams, batchIndex, sourceImage, _maskCoeffCount);
            }
            finally
            {
                // proto 张量较大（如 32×160×160），解析完成后立刻松开引用，避免跨次推理常驻
                _proto = null;
            }
        }

        /// <summary>
        /// 构建最终结果列表（对应 ultralytics SegmentPredictor.construct_results）：
        /// 直接用 BboxDetection 转移属性新建 SegmentDetection（不走 ConstructResult），
        /// 再逐 det 调用 <see cref="ConstructResult"/> —— 单个检测的 mask 解码（DecodeMask
        /// 只消费该检测自身数据）、轮廓限制（可选 bbox 裁剪）、轮廓特征与派生指标
        /// （面积/周长）均在单个结果构造时完成，灰度统计（轮廓内部目标）在循环中补齐。
        /// </summary>
        protected override List<Detection> ConstructResults(
            List<BboxDetection> preds, LetterBoxParams lbParams, int batchIndex, Mat sourceImage)
        {
            if (preds.Count == 0)
                return new List<Detection>();

            // 灰度统计：整幅转灰度一次（多目标时避免逐 bbox 重复转换；
            // 单通道图只读复用源图，不转移 Mat 所有权）
            using var grayBuf = new Mat();
            Mat gray = ToGray(sourceImage, grayBuf);

            // 1. 属性转移：直接用 BboxDetection 承接（mask 解码与指标计算留在 ConstructResult）
            var segs = new List<SegmentDetection>(preds.Count);
            foreach (var pred in preds)
            {
                segs.Add(new SegmentDetection
                {
                    ClassId = pred.ClassId,
                    ClassName = pred.ClassName,
                    Confidence = pred.Confidence,
                    X = pred.X,
                    Y = pred.Y,
                    Width = pred.Width,
                    Height = pred.Height,
                    RawExtraData = pred.RawExtraData // 附加列随新对象转移（掩码系数 / end2end 掩码点）
                });
            }

            // 2. 逐 det 构造最终结果：ConstructResult 内完成该检测的 mask 解码 + 轮廓特征 +
            //    派生指标 + 灰度统计（无有效轮廓直接报错，不退化 bbox）
            for (int i = 0; i < segs.Count; i++)
                ConstructResult(segs[i], lbParams, gray);

            return segs.Cast<Detection>().ToList();
        }

        /// <summary>
        /// 构建单个最终结果（对应 ultralytics SegmentPredictor.construct_result）：
        /// BboxDetection 不能直接 as 成 SegmentDetection，属性已由 ConstructResults 转移。
        /// 此处完成单个检测的 mask 解码（standard/nms 掩码系数或 end2end 掩码点）、
        /// 可选的轮廓限制在 bbox 内（无有效轮廓直接报错，不静默退化 bbox），调用基类补齐面积
        /// （bbox 宽×高）与 bbox 灰度统计（随后被覆盖），再计算周长与轮廓特征
        /// （面积覆盖为轮廓面积、外接矩形、骨架长度）与灰度统计（轮廓内部目标）。
        /// </summary>
        protected override Detection ConstructResult(BboxDetection pred, LetterBoxParams lbParams, Mat gray)
        {
            var seg = (SegmentDetection)pred;

            // 1. 单个检测的 mask 解码（DecodeMask 只消费该检测自身数据；返回字典：
            //    ["contour"] 最大轮廓（原图坐标），["binaryMask"] bbox 局部二值掩码，
            //    ["offset"] 局部空间 → 原图坐标的平移量）
            Mat binaryMask = null;
            Point2f maskOffset = default;
            if (_proto != null && _maskCoeffCount > 0)
            {
                // standard/nms：RawExtraData 为掩码系数
                var decoded = DecodeMask(seg, lbParams);
                seg.MaskContour = (List<Point2f>)decoded["contour"];
                binaryMask = (Mat)decoded["binaryMask"];
                maskOffset = (Point2f)decoded["offset"];
            }
            else
            {
                // end2end：无 proto，RawExtraData 为掩码点对（LetterBox 空间），逆变换构造轮廓；
                // 解码失败（模型输出缺少掩码点列或有效点不足 3 个）属程序逻辑异常，直接报错，
                // 不静默产生无轮廓检测（异常由工具层 RunAsync 统一捕获形成失败结果）
                seg.MaskContour = DecodeEndToEndContour(seg.RawExtraData, lbParams);
                if (seg.MaskContour == null)
                {
                    string reason = seg.RawExtraData == null
                        ? "模型输出缺少掩码点列"
                        : "有效掩码点不足 3 个";
                    throw new InvalidOperationException(
                        $"end2end 掩码点解码失败（Class={seg.ClassId}，置信度={seg.Confidence:F3}）：{reason}");
                }
            }

            // 2. 轮廓限制在 bbox 框内（关闭时保留框外轮廓；standard/nms 解码时已按 bbox 清零掩码，
            //    此处兜底裁剪，end2end 在开启时必需）
            if (_clipSegmentToBbox && seg.MaskContour != null && seg.MaskContour.Count >= 3)
            {
                seg.MaskContour = ClipContourToRect(seg.MaskContour,
                    (float)seg.X, (float)seg.Y, (float)(seg.X + seg.Width), (float)(seg.Y + seg.Height));
                if (seg.MaskContour.Count < 3)
                    seg.MaskContour = null;
            }

            // 2.5 无有效轮廓属程序逻辑异常，直接报错（分割目标必须有轮廓，不静默退化 bbox；
            //     异常由工具层 RunAsync 统一捕获形成失败结果）
            if (seg.MaskContour == null || seg.MaskContour.Count < 3)
            {
                binaryMask?.Dispose();
                throw new InvalidOperationException(
                    $"分割目标无有效轮廓（Class={seg.ClassId}，置信度={seg.Confidence:F3}）：轮廓点不足 3 个");
            }

            // 3. 基类补齐面积（bbox 宽×高，步骤 5 覆盖为轮廓面积）与 bbox 灰度统计
            //    （步骤 6 覆盖为轮廓灰度统计）
            base.ConstructResult(pred, lbParams, gray);

            // 4. 周长（轮廓有效性已由步骤 2.5 保证；Point2f 直接计算，比取整像素点更精确）
            var pts = seg.MaskContour.ToArray();
            seg.PerimeterPixels = Cv2.ArcLength(pts, true);

            // 5. 轮廓特征（面积覆盖基类的 bbox 面积 /BoundingRect/MinAreaRect/骨架长度；
            //    骨架长度需掩码栅格，end2end 为 0）
            ComputeContourFeatures(seg, seg.MaskContour, binaryMask, maskOffset);

            // 6. 灰度统计：目标 = 轮廓内部（轮廓有效性已由步骤 2.5 保证）
            ComputeContourGrayStats(seg, gray);
            binaryMask?.Dispose();

            return pred;
        }

        /// <summary>
        /// 解码单个检测的 Mask（standard/nms 路径），只消费该检测自身的数据
        /// （RawExtraData 掩码系数 + X/Y/Width/Height bbox，局部上采样裁剪用），不写回检测对象，
        /// 由 <see cref="ConstructResult"/> 逐 det 调用。
        /// 返回字典：
        ///   ["contour"]    最大轮廓（原图坐标 Point2f 列表；无有效系数/无轮廓为 null）
        ///   ["binaryMask"] bbox 局部二值掩码（0/255，与原图分辨率一致、与原图坐标相差 offset 平移；
        ///                  调用方在特征计算后 Dispose）
        ///   ["offset"]     局部空间 → 原图坐标的平移量（Point2f，特征计算回退局部坐标用）
        ///
        /// 管线：coeffs @ proto → 裁剪 LetterBox padding（scale_masks）→ 上采样
        /// （开启 bbox 裁剪时为 bbox 局部上采样：YOLO crop_mask，双线性插值是局部运算，
        /// 局部上采样与整幅上采样在 bbox 内值一致，小目标时比整幅上采样快 1~2 个数量级；
        /// 关闭时上采样整幅有效区域）→ 阈值化 →（开启时）bbox 外清零 → 轮廓。
        /// proto 数据、batch 槽位与掩码系数长度取自 PostProcess 暂存的类字段
        /// （_proto/_protoH/_protoW/_batchIndex/_maskCoeffCount），无需作为参数传入。
        /// </summary>
        /// <param name="det">单个检测（RawExtraData 掩码系数 + bbox，局部上采样裁剪用）</param>
        /// <param name="lbParams">LetterBox 参数（原图/模型尺寸与 padding 偏移）</param>
        private Dictionary<string, object> DecodeMask(BboxDetection det, LetterBoxParams lbParams)
        {
            var result = new Dictionary<string, object>
            {
                ["contour"] = null,
                ["binaryMask"] = null,
                ["offset"] = new Point2f()
            };
            var coeffs = det.RawExtraData;
            if (coeffs == null || coeffs.Length != _maskCoeffCount)
                return result;

            int origH = lbParams.OrigShape.Height;
            int origW = lbParams.OrigShape.Width;
            int modelH = lbParams.NewShape.Height;
            int modelW = lbParams.NewShape.Width;
            int newUnpadW = lbParams.NewUnpad.Width;
            int newUnpadH = lbParams.NewUnpad.Height;

            // 将 LetterBox padding 从模型输入坐标映射到 proto 坐标
            // Proto 覆盖整个 LetterBox 图像（含 padding），需裁剪出有效区域（YOLO scale_masks）
            int leftProto = (int)((long)lbParams.Left * _protoW / modelW);
            int topProto = (int)((long)lbParams.Top * _protoH / modelH);
            int validWProto = (int)((long)newUnpadW * _protoW / modelW);
            int validHProto = (int)((long)newUnpadH * _protoH / modelH);

            // 边界保护
            if (leftProto < 0) leftProto = 0;
            if (topProto < 0) topProto = 0;
            if (leftProto + validWProto > _protoW) validWProto = _protoW - leftProto;
            if (topProto + validHProto > _protoH) validHProto = _protoH - topProto;

            bool hasValidPadding = validWProto > 0 && validHProto > 0
                && (leftProto > 0 || topProto > 0 || validWProto < _protoW || validHProto < _protoH);

            // ── 1. 单检测 mask logits（GEMM 矩阵运算替代逐像素三层循环，不含 sigmoid）──
            // 对应 YOLO: coeffs @ protos.view(c, -1) → (1, mh*mw) logits
            // proto 布局为 [B][m][h][w]（通道优先），该图 proto 切片按 batchIndex 偏移，
            // 与 Mat 行优先布局（C 行 × H*W 列）完全一致；
            // fixed 固定后零拷贝包装为 Mat；GEMM (1×C) @ (C×N) → (1×N)，N = protoH*protoW
            using var coeffMat = new Mat(1, _maskCoeffCount, MatType.CV_32FC1);
            for (int m = 0; m < _maskCoeffCount; m++)
                coeffMat.Set(0, m, coeffs[m]);

            using var logitsMat = new Mat();
            unsafe
            {
                fixed (float* protoPtr = _proto.Buffer.Span)
                using (var protoMat = Mat.FromPixelData(
                    _maskCoeffCount, _protoH * _protoW, MatType.CV_32FC1,
                    (IntPtr)(protoPtr + _batchIndex * _maskCoeffCount * _protoH * _protoW), 0))
                {
                    // src3 传空 Mat：beta=0 时 OpenCV 不访问 src3，
                    // 但 OpenCvSharp 包装层会拦截 null 引用（ArgumentNullException: src3）
                    using var gemmSrc3 = new Mat();
                    Cv2.Gemm(coeffMat, protoMat, 1, gemmSrc3, 0, logitsMat, GemmFlags.None);
                }
            }

            using var logits2d = logitsMat.Reshape(1, _protoH);

            // ── 2. 裁剪 LetterBox padding（YOLO scale_masks）──
            Mat cropSource;
            if (hasValidPadding)
            {
                cropSource = new Mat(logits2d,
                    new OpenCvSharp.Rect(leftProto, topProto, validWProto, validHProto));
            }
            else
            {
                cropSource = logits2d;
            }

            try
            {
                // ── 3. 上采样范围映射回 proto 有效区域坐标 ──
                // 开启 bbox 裁剪：bbox 局部（YOLO crop_mask），扩大 1px 边距避免边界处 mask 被裁切，
                // 再外扩 2 proto px 覆盖双线性插值核。
                // 关闭 bbox 裁剪：整幅原图，轮廓可超出检测框。
                int bx1, by1, bx2, by2;
                if (_clipSegmentToBbox)
                {
                    bx1 = Math.Max(0, (int)det.X - 1);
                    by1 = Math.Max(0, (int)det.Y - 1);
                    bx2 = Math.Min(origW, (int)(det.X + det.Width) + 1);
                    by2 = Math.Min(origH, (int)(det.Y + det.Height) + 1);
                }
                else
                {
                    bx1 = 0;
                    by1 = 0;
                    bx2 = origW;
                    by2 = origH;
                }
                if (bx2 <= bx1 || by2 <= by1)
                    return result;

                double scaleX = cropSource.Width / (double)origW;   // validWProto / origW
                double scaleY = cropSource.Height / (double)origH;  // validHProto / origH
                int rx0 = Math.Max(0, (int)Math.Floor(bx1 * scaleX - 2));
                int ry0 = Math.Max(0, (int)Math.Floor(by1 * scaleY - 2));
                int rx1 = Math.Min(cropSource.Width, (int)Math.Ceiling(bx2 * scaleX + 2));
                int ry1 = Math.Min(cropSource.Height, (int)Math.Ceiling(by2 * scaleY + 2));
                if (rx1 <= rx0 || ry1 <= ry0)
                    return result;

                using var bboxProto = new Mat(cropSource,
                    new OpenCvSharp.Rect(rx0, ry0, rx1 - rx0, ry1 - ry0));

                // ── 4. 双线性上采样到原图分辨率 ──
                // 开启 bbox 裁剪时只上采样 bbox 局部（与整幅上采样同一缩放比）。双线性插值是局部运算，
                // 局部上采样与整幅上采样在 bbox 内的值一致，小目标时工作量降 1~2 个数量级；
                // 关闭时上采样整幅有效区域。先上采样 float logits 再二值化（避免低分辨率下的锯齿轮廓）
                int dstW = (int)Math.Round((rx1 - rx0) / scaleX);
                int dstH = (int)Math.Round((ry1 - ry0) / scaleY);
                using var upscaledLogits = new Mat();
                Cv2.Resize(bboxProto, upscaledLogits,
                    new OpenCvSharp.Size(dstW, dstH), 0, 0, InterpolationFlags.Linear);

                // ── 5. 阈值化（logit > 0 ⇔ sigmoid > 0.5，对应 YOLO .gt_(0.0)）──
                // Compare GT 一次原生 pass 直接产出 8U 0/255 二值图（替代 Threshold + ConvertTo 两次 pass）
                var binaryMask = new Mat();
                Cv2.Compare(upscaledLogits, new Scalar(0), binaryMask, CmpTypes.GT);

                // ── 5.5 bbox 外区域清零（仅开启 bbox 裁剪时）：把轮廓限制在 bbox 框内 ──
                // 局部上采样空间与原图分辨率一致（dstW≈(rx1-rx0)/scaleX），
                // 局部坐标 = 原图坐标 − (rx0/scaleX, ry0/scaleY)；mask logits 在 bbox 外
                // 可能有残留响应（相邻目标粘连、插值边缘溢出），先清零 bbox 外区域，
                // 保证 FindContours 得到的轮廓不越出 bbox
                double offsetX = rx0 / scaleX;
                double offsetY = ry0 / scaleY;
                result["offset"] = new Point2f((float)offsetX, (float)offsetY);
                if (_clipSegmentToBbox)
                {
                    int bLeft = Math.Max(0, Math.Min(dstW, (int)Math.Round(det.X - offsetX)));
                    int bTop = Math.Max(0, Math.Min(dstH, (int)Math.Round(det.Y - offsetY)));
                    int bRight = Math.Max(0, Math.Min(dstW, (int)Math.Round(det.X + det.Width - offsetX)));
                    int bBottom = Math.Max(0, Math.Min(dstH, (int)Math.Round(det.Y + det.Height - offsetY)));
                    if (bLeft > 0)
                        binaryMask[new OpenCvSharp.Rect(0, 0, bLeft, dstH)].SetTo(Scalar.All(0));
                    if (bTop > 0)
                        binaryMask[new OpenCvSharp.Rect(0, 0, dstW, bTop)].SetTo(Scalar.All(0));
                    if (bRight < dstW)
                        binaryMask[new OpenCvSharp.Rect(bRight, 0, dstW - bRight, dstH)].SetTo(Scalar.All(0));
                    if (bBottom < dstH)
                        binaryMask[new OpenCvSharp.Rect(0, bBottom, dstW, dstH - bBottom)].SetTo(Scalar.All(0));
                }

                // ── 6. 提取轮廓 ──
                OpenCvSharp.Point[][] contours;
                OpenCvSharp.HierarchyIndex[] hierarchy;
                Cv2.FindContours(binaryMask, out contours, out hierarchy,
                    RetrievalModes.External, ContourApproximationModes.ApproxSimple);

                // ── 7. 取最大轮廓，映射回原图坐标 ──
                if (contours.Length > 0)
                {
                    var largest = contours.OrderByDescending(c => Cv2.ContourArea(c)).First();
                    result["contour"] = largest.Select(p =>
                        new Point2f((float)(p.X + offsetX), (float)(p.Y + offsetY))).ToList();
                }

                // 二值掩码所有权转交返回字典（ConstructResult 计算特征后 Dispose）
                result["binaryMask"] = binaryMask;
            }
            finally
            {
                if (hasValidPadding)
                    cropSource.Dispose();
            }

            return result;
        }

        /// <summary>
        /// 端到端输出掩码点解码（构造阶段单个检测）：原始点对（LetterBox 空间）逆变换回原图坐标，
        /// 过滤空点后返回轮廓（不足 3 点时返回 null；bbox 限制由 ConstructResult 完成）。
        /// </summary>
        /// <param name="rawPoints">[x0, y0, x1, y1, ...] LetterBox 空间原始点对（null 时返回 null）</param>
        /// <param name="lbParams">该图 LetterBox 几何参数</param>
        private static List<Point2f> DecodeEndToEndContour(float[] rawPoints, LetterBoxParams lbParams)
        {
            if (rawPoints == null || rawPoints.Length < 6) // 至少 3 个点 (x, y 对)
                return null;

            float ratioW = (float)lbParams.Ratio.Width;
            float ratioH = (float)lbParams.Ratio.Height;
            float padLeft = lbParams.Left;
            float padTop = lbParams.Top;

            int numPoints = rawPoints.Length / 2;
            var points = new List<Point2f>();
            for (int p = 0; p < numPoints; p++)
            {
                float px = (rawPoints[p * 2] - padLeft) / ratioW;
                float py = (rawPoints[p * 2 + 1] - padTop) / ratioH;
                if (px > 0 || py > 0) // 跳过空点
                    points.Add(new Point2f(px, py));
            }
            return points.Count < 3 ? null : points;
        }

        /// <summary>
        /// 计算轮廓特征（构造阶段单个检测）：Area（轮廓面积，覆盖基类构造的 bbox 面积）、
        /// BoundingRectWidth/Height、MinAreaRectLength/Width、SkeletonLength（骨架长度需掩码栅格，end2end 无栅格 → 保持默认 0）。
        /// 轮廓为原图坐标；binaryMask 为 bbox 局部空间，与原图坐标相差 maskOffset 平移
        /// （面积/周长类特征平移不变，骨架长度需回退到掩码空间计算）。
        /// </summary>
        internal static void ComputeContourFeatures(SegmentDetection seg, List<Point2f> contour,
            Mat binaryMask, Point2f maskOffset)
        {
            var pts = contour.ToArray();

            seg.Area = Cv2.ContourArea(pts);

            var br = Cv2.BoundingRect(pts);
            seg.BoundingRectWidth = br.Width;
            seg.BoundingRectHeight = br.Height;

            var mar = Cv2.MinAreaRect(pts);
            seg.MinAreaRectLength = Math.Max(mar.Size.Width, mar.Size.Height);
            seg.MinAreaRectWidth = Math.Min(mar.Size.Width, mar.Size.Height);

            if (binaryMask != null)
            {
                // 骨架长度在掩码的 bbox 局部空间计算：轮廓回退 maskOffset 平移量
                var localPts = contour.Select(p => new OpenCvSharp.Point(
                    (int)Math.Round(p.X - maskOffset.X), (int)Math.Round(p.Y - maskOffset.Y))).ToArray();
                seg.SkeletonLength = ComputeCenterlineLength(binaryMask, localPts);
            }
        }

        /// <summary>
        /// 计算分割目标的灰度统计（AvgGrayValue 与 Contrast），基于原始输入灰度图：
        /// 目标 = 轮廓内部；周围环境窗口 = bbox 外扩 margin 的外扩矩形（margin = max(3, bbox 短边/4)，随目标尺寸自适应），
        /// 环境 = 外扩矩形内轮廓外全部像素。
        /// 对比度 = |目标均值 − 环境均值|；区域缺失或计算失败时保留默认值 0。
        /// 轮廓有效性已由 <see cref="ConstructResult"/> 保证（无有效轮廓直接报错，不退化 bbox）。
        /// </summary>
        /// <param name="seg">分割目标（轮廓在原图坐标；开启 bbox 裁剪时已限制在检测框内）</param>
        /// <param name="gray">整幅灰度图（与原图同尺寸）</param>
        internal static void ComputeContourGrayStats(SegmentDetection seg, Mat gray)
        {
            var contour = seg.MaskContour;

            int roiX = Math.Max(0, (int)seg.X);
            int roiY = Math.Max(0, (int)seg.Y);
            int roiW = Math.Min((int)seg.Width, gray.Width - roiX);
            int roiH = Math.Min((int)seg.Height, gray.Height - roiY);
            if (roiW <= 0 || roiH <= 0)
                return;

            try
            {
                // 外扩矩形（周围环境窗口）：bbox 外扩 margin，margin 取 bbox 短边的 1/4
                // （最小 3px），随目标尺寸自适应
                int margin = Math.Max(3, (int)Math.Round(Math.Min(roiW, roiH) / 4.0));
                int outX = Math.Max(0, roiX - margin);
                int outY = Math.Max(0, roiY - margin);
                int outX2 = Math.Min(gray.Width, roiX + roiW + margin);
                int outY2 = Math.Min(gray.Height, roiY + roiH + margin);
                // 未做 bbox 裁剪时轮廓可能超出外扩矩形，把窗口扩到包住轮廓（夹在图像内）
                if (contour != null)
                {
                    for (int i = 0; i < contour.Count; i++)
                    {
                        var p = contour[i];
                        if (p.X < outX) outX = Math.Max(0, (int)Math.Floor(p.X));
                        if (p.Y < outY) outY = Math.Max(0, (int)Math.Floor(p.Y));
                        int px = (int)Math.Ceiling(p.X);
                        int py = (int)Math.Ceiling(p.Y);
                        if (px > outX2) outX2 = Math.Min(gray.Width, px);
                        if (py > outY2) outY2 = Math.Min(gray.Height, py);
                    }
                }
                int outW = outX2 - outX;
                int outH = outY2 - outY;

                // 目标 = 轮廓内部；周围环境 = 外扩矩形内轮廓外全部像素。
                // 掩码尺寸与外扩矩形一致，轮廓顶点平移外扩矩形原点后填充
                using var targetMask = new Mat(outH, outW, MatType.CV_8UC1, Scalar.All(0));
                var pts = contour
                    .Select(p => new OpenCvSharp.Point((int)p.X - outX, (int)p.Y - outY))
                    .ToArray();
                Cv2.FillPoly(targetMask, new[] { pts }, Scalar.White);
                int targetPixels = Cv2.CountNonZero(targetMask);
                if (targetPixels <= 0)
                    return; // 填充为空：保留默认值 0

                using var contourOuterRoi = new Mat(gray, new OpenCvSharp.Rect(outX, outY, outW, outH));

                // 轮廓内平均灰度
                Cv2.MeanStdDev(contourOuterRoi, out var contourMean, out _, targetMask);
                seg.AvgGrayValue = contourMean.Val0;

                // 对比度 = |轮廓内平均灰度 − 轮廓外平均灰度|
                // 轮廓外均值 = (外扩矩形总灰度 − 轮廓内总灰度) / 轮廓外面积
                Cv2.MeanStdDev(contourOuterRoi, out var contourOuterMean, out _);
                double outerArea = (double)outW * outH;
                int outsidePixels = (int)outerArea - targetPixels;
                seg.Contrast = 0;
                if (outsidePixels > 0)
                {
                    double outsideMean = (contourOuterMean.Val0 * outerArea - contourMean.Val0 * targetPixels) / outsidePixels;
                    seg.Contrast = Math.Abs(contourMean.Val0 - outsideMean);
                }
            }
            catch
            {
                // ROI 计算失败时保留默认值 0
            }
        }

        /// <summary>
        /// Sutherland-Hodgman 多边形裁剪：把轮廓点裁到矩形 [x0, x1] × [y0, y1] 内，
        /// 依次用矩形四条边裁剪，交点由跨边线段线性插值得到。
        /// </summary>
        private static List<Point2f> ClipContourToRect(List<Point2f> points, float x0, float y0, float x1, float y1)
        {
            var clipped = ClipByEdge(points, p => p.X >= x0,
                (a, b) => new Point2f(x0, a.Y + (b.Y - a.Y) * (x0 - a.X) / (b.X - a.X)));
            clipped = ClipByEdge(clipped, p => p.X <= x1,
                (a, b) => new Point2f(x1, a.Y + (b.Y - a.Y) * (x1 - a.X) / (b.X - a.X)));
            clipped = ClipByEdge(clipped, p => p.Y >= y0,
                (a, b) => new Point2f(a.X + (b.X - a.X) * (y0 - a.Y) / (b.Y - a.Y), y0));
            clipped = ClipByEdge(clipped, p => p.Y <= y1,
                (a, b) => new Point2f(a.X + (b.X - a.X) * (y1 - a.Y) / (b.Y - a.Y), y1));
            return clipped;
        }

        /// <summary>
        /// Sutherland-Hodgman 单边裁剪：保留边内侧的点，跨边线段插入与裁剪边的交点。
        /// 跨边时两端点必分居裁剪边两侧，插值分母不为 0。
        /// </summary>
        private static List<Point2f> ClipByEdge(List<Point2f> input, Func<Point2f, bool> inside, Func<Point2f, Point2f, Point2f> intersect)
        {
            if (input.Count == 0)
                return input;
            var output = new List<Point2f>(input.Count + 4);
            var s = input[input.Count - 1];
            bool sIn = inside(s);
            foreach (var p in input)
            {
                bool pIn = inside(p);
                if (pIn != sIn)
                    output.Add(intersect(s, p));
                if (pIn)
                    output.Add(p);
                s = p;
                sIn = pIn;
            }
            return output;
        }

        /// <summary>
        /// 计算轮廓区域的中心线长度（弧长，像素）。
        /// 原理：细长目标外轮廓周长 ≈ 2×(中心线长 + 线宽)，即 长度 = 周长/2 + 2 − 线宽（+2 为
        /// 像素角点周长到像素中心模型的修正）。周长用 ε=1px 的 DP 近似多边形计算，
        /// 消除栅格化锯齿对弧线周长的膨胀。线宽由距离变换取得：ZHANGSUEN 骨架定位中心线，
        /// 取骨架点到边界距离的中位数 ×2 作为线宽；块状目标骨架会塌缩成 1~2 个点
        /// （ZHANGSUEN 固有行为），此时退化为 2×最大内切距离。离散距离变换存在 1px 奇偶偏差，
        /// 用面积一致性（线宽 × 长度 ≈ 面积）在 {2h, 2h−1} 中选取。
        /// </summary>
        /// <param name="binaryMask">bbox 局部二值掩码（0/255，与原图分辨率一致的局部空间，与原图坐标相差 maskOffset 平移）</param>
        /// <param name="contour">目标轮廓（同一空间坐标）</param>
        internal static double ComputeCenterlineLength(Mat binaryMask, OpenCvSharp.Point[] contour)
        {
            // 周长用 ε=1px 的 DP 近似多边形计算：栅格化轮廓的 1px 锯齿会把弧线周长撑大 5% 左右
            var smoothContour = Cv2.ApproxPolyDP(contour, 1.0, true);
            double perimeter = (smoothContour != null && smoothContour.Length >= 2)
                ? Cv2.ArcLength(smoothContour, true)
                : Cv2.ArcLength(contour, true);
            if (perimeter < 2) return 0;

            // 1. 只保留当前轮廓区域（避免相邻目标干扰）
            using var regionMask = new Mat(binaryMask.Size(), MatType.CV_8UC1);
            regionMask.SetTo(Scalar.All(0));
            Cv2.DrawContours(regionMask, new[] { contour }, -1, Scalar.White, -1);
            // 像素面积（与距离变换同为像素单位；轮廓多边形面积经像素角点，比像素计数少一圈，不可混用）
            double area = Cv2.CountNonZero(regionMask);
            if (area < 1) return 0;

            // 2. 距离变换（外扩 1px 背景边保证存在外部零点，MaskPrecise 为精确欧氏距离）
            using var padded = new Mat();
            Cv2.CopyMakeBorder(regionMask, padded, 1, 1, 1, 1, BorderTypes.Constant, Scalar.All(0));
            using var dist = new Mat();
            Cv2.DistanceTransform(padded, dist, DistanceTypes.L2, DistanceTransformMasks.Precise,
                MatType.CV_32F);

            // 3. 中心线半宽：取骨架点距离变换的中位数（抗端点/分叉处的低值拖低均值）；
            //    块状目标骨架塌缩（<2 点）时用最大内切距离。
            //    细化必须在带 1px 背景边的 padded 上做：OpenCV thinning 不处理图像边缘像素，
            //    贴边目标（bbox 裁剪必然贴边）在无边的图上会原样返回不细化
            double halfWidth;
            using (var skeleton = new Mat())
            {
                CvXImgProc.Thinning(padded, skeleton, ThinningTypes.ZHANGSUEN);
                if (Cv2.CountNonZero(skeleton) >= 2)
                {
                    // 本版本 FindNonZero 仅有 OutputArray 重载，先取到 Mat 再逐行读取（输出为 Nx1 CV_32SC2）
                    using var idx = new Mat();
                    Cv2.FindNonZero(skeleton, idx);
                    var widths = new float[idx.Rows];
                    for (int i = 0; i < idx.Rows; i++)
                    {
                        var p = idx.At<OpenCvSharp.Point>(i, 0);
                        widths[i] = dist.At<float>(p.Y, p.X); // skeleton 与 dist 同为 padded 坐标
                    }
                    Array.Sort(widths);
                    halfWidth = widths[widths.Length / 2];
                }
                else
                {
                    Cv2.MinMaxLoc(dist, out _, out halfWidth);
                }
            }
            if (halfWidth < 0.5) return 0;

            // 4. 长度 = 周长/2 + 2 − 线宽（+2 为像素角点周长到像素中心模型的修正：
            //    两端各差 1px）；离散距离变换有 1px 奇偶偏差，
            //    用面积一致性（线宽 × 长度 ≈ 面积）在 {2h, 2h−1} 中二选一
            double halfPerimeter = perimeter / 2;
            double wEven = 2 * halfWidth;
            double errEven = Math.Abs(wEven * (halfPerimeter + 2 - wEven) - area);
            double wOdd = wEven - 1;
            double errOdd = wOdd < 1 ? double.MaxValue : Math.Abs(wOdd * (halfPerimeter + 2 - wOdd) - area);
            double width = errEven <= errOdd ? wEven : wOdd;
            return halfPerimeter + 2 - width;
        }
    }
}
