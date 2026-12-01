using System;
using System.Collections.Generic;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// YOLO ONNX 目标检测（bbox）推理提供者。
    /// 支持 YOLOv8/YOLO11 检测、分割（bbox 部分）、姿态（bbox 部分）等模型的 ONNX 推理，
    /// 含阈值过滤、LetterBox 逆变换和外部 NMS。mask/proto 等模型特定附加数据
    /// 由子类（如 <see cref="YoloOnnxSegmentInferencer"/>）重写 <see cref="PostProcess"/>
    /// 和 <see cref="ConstructResults"/>/<see cref="ConstructResult"/> 消费。
    /// 会话初始化、元数据解析和推理管线由基类 <see cref="AIOnnxInferenceBase"/> 提供，
    /// 本类只负责 YOLO 模型的输出解析（PostProcess）。
    /// </summary>
    public class YoloOnnxBboxInferencer : AIOnnxInferenceBase
    {
        /// <summary>日志前缀</summary>
        protected override string LogPrefix => "YOLO ONNX";

        // 每次 Run 传入的解析参数（RunOnnx 调用 PostProcess 时使用）
        private float _scoreThreshold;
        private float _iouThreshold;

        /// <summary>
        /// 运行 YOLO 目标检测批量推理，返回按输入顺序对齐的逐图检测列表
        /// （单图推理时传入单元素列表，返回的列表含 1 个元素）。
        /// 内部完成 LetterBox 预处理 → 推理 → 坐标逆变换，返回的检测坐标在原始图像空间。
        /// LetterBox 目标尺寸与 End2End 模式由基类初始化时从模型元数据解析。
        /// 元素为各模型自己的具体检测类型，调用方按需 as 转换。
        /// <paramref name="slice"/> 优先于模型 metadata 的 slice 参数；两边都没有则整图推理。
        /// </summary>
        /// <param name="inputMats">原始输入图像列表（处理写入内部缓冲，不修改输入图）</param>
        public List<List<Detection>> Run(List<Mat> inputMats,
            float scoreThreshold, float iouThreshold, CancellationToken ct,
            SliceOptions slice = null)
        {
            var resolved = ResolveSliceOptions(slice);
            if (resolved == null)
                return RunFullImage(inputMats, scoreThreshold, iouThreshold, ct);

            return RunSliced(inputMats, scoreThreshold, iouThreshold, resolved, ct);
        }

        /// <summary>
        /// 整图推理（不做切片解析）。切片分支对裁剪图调用本方法，避免 metadata.slice 再次触发切片。
        /// </summary>
        protected List<List<Detection>> RunFullImage(
            List<Mat> inputMats, float scoreThreshold, float iouThreshold, CancellationToken ct)
        {
            _scoreThreshold = scoreThreshold;
            _iouThreshold = iouThreshold;
            return RunOnnx(inputMats, ct);
        }

        /// <summary>
        /// 切片推理：裁剪 → 整图路径推理（低 conf）→ 平移回原图 → 逐类 Greedy-NMM → 按最终 conf 过滤。
        /// </summary>
        private List<List<Detection>> RunSliced(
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

                    _scoreThreshold = sliceScore;
                    _iouThreshold = iouThreshold;
                    var cropResults = RunOnnx(crops, ct);

                    var shifted = new List<BboxDetection>();
                    for (int i = 0; i < cropResults.Count; i++)
                    {
                        int ox = windows[i].XMin;
                        int oy = windows[i].YMin;
                        foreach (var det in cropResults[i])
                        {
                            if (!(det is BboxDetection box))
                                continue;
                            shifted.Add(new BboxDetection
                            {
                                ClassId = box.ClassId,
                                ClassName = box.ClassName,
                                Confidence = box.Confidence,
                                X = box.X + ox,
                                Y = box.Y + oy,
                                Width = box.Width,
                                Height = box.Height
                            });
                        }
                    }

                    var merged = SliceOps.MergeBboxDetections(
                        shifted, options.MatchThreshold, options.MatchMetric);

                    // 合并后再按调用方分数阈值过滤，并在原图上重算派生指标
                    using var grayBuf = new Mat();
                    Mat gray = ToGray(src, grayBuf);
                    var final = new List<Detection>();
                    foreach (var det in merged)
                    {
                        if (det.Confidence < scoreThreshold)
                            continue;
                        det.Area = det.Width * det.Height;
                        ComputeBboxGrayStats(det, gray);
                        final.Add(det);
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
        /// 后处理：按模型元数据选择解析路径——
        /// End2End → 端到端输出解析；Nms（nms=true 导出，图内已做 NMS）→ 已过滤输出解析；
        /// 否则 → 标准 YOLO 输出解析（含外部 NMS）。
        /// extraCount（附加列数量）由派生类后处理提取后传入（如 seg 的 mask 系数个数），
        /// 供类别数推断与附加列读取守卫使用，本类不接触 proto。
        /// </summary>
        /// <param name="outputs">已转换为 float 的推理输出张量列表（batch 级转换一次，按输出顺序排列）</param>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            if (_modelMetadata?.End2End == true)
                return ParseEndToEndOutput(outputs, _scoreThreshold, lbParams, batchIndex, sourceImage);
            if (_modelMetadata?.Nms == true)
                return ParseNmsOutput(outputs, _scoreThreshold, lbParams, batchIndex, extraCount, sourceImage);
            return ParseStandardOutput(outputs, _scoreThreshold, _iouThreshold, lbParams, batchIndex, extraCount, sourceImage);
        }

        /// <summary>
        /// 优先使用模型元数据 names 映射类别名（Ultralytics 导出），否则使用类别 ID 字符串。
        /// </summary>
        private string GetClassName(int classId)
        {
            if (_modelMetadata?.Names != null && _modelMetadata.Names.TryGetValue(classId, out var name))
                return name;
            return classId.ToString();
        }

        /// <summary>
        /// 构建最终结果列表（对应 ultralytics BasePredictor.construct_results）。
        /// 默认逐 pred 调用 <see cref="ConstructResult"/>（灰度统计在 ConstructResult 内补齐，
        /// 基于原始输入图，bbox 目标）；
        /// 子类（seg/pose/semantic 等）重写以消费 <see cref="BboxDetection.RawExtraData"/>
        /// 完成各自的附加处理（分割路径用轮廓计算灰度统计）。
        /// </summary>
        /// <param name="preds">NMS 后保留的中间检测（含 RawExtraData 附加列）</param>
        /// <param name="lbParams">该图 LetterBox 几何参数</param>
        /// <param name="batchIndex">当前解析的图在 batch 中的索引</param>
        /// <param name="sourceImage">该图的原始输入图像（灰度统计在此读取像素）</param>
        protected virtual List<Detection> ConstructResults(
            List<BboxDetection> preds, LetterBoxParams lbParams, int batchIndex, Mat sourceImage)
        {
            var results = new List<Detection>(preds.Count);
            if (preds.Count == 0)
                return results;

            // 灰度统计：整幅转灰度一次（多目标时避免逐 bbox 重复转换；
            // 单通道图只读复用源图，不转移 Mat 所有权）
            using var grayBuf = new Mat();
            Mat gray = ToGray(sourceImage, grayBuf);

            foreach (var pred in preds)
            {
                results.Add(ConstructResult(pred, lbParams, gray));
            }
            return results;
        }

        /// <summary>
        /// 构建单个最终结果（对应 ultralytics BasePredictor.construct_result）。
        /// 默认直接返回中间 pred 上转（detect 模型零拷贝），并在此完成派生指标：
        /// 面积 = bbox 宽×高（detect 通用；分割路径由子类覆盖为轮廓面积）、
        /// 灰度统计（bbox 目标；分割路径由子类覆盖为轮廓灰度统计）。
        /// 分割专属指标（周长、轮廓特征）由子类 <see cref="YoloOnnxSegmentInferencer"/> 计算。
        /// 子类重写时先完成自身的 mask 解码与轮廓收尾，再调用本方法补齐派生指标。
        /// </summary>
        /// <param name="pred">单个检测（bbox 坐标 + 类别）</param>
        /// <param name="lbParams">LetterBox 参数（原图/模型尺寸与 padding 偏移）</param>
        /// <param name="gray">整幅灰度图（与原图同尺寸，灰度统计在此读取像素）</param>
        protected virtual Detection ConstructResult(BboxDetection pred, LetterBoxParams lbParams, Mat gray)
        {
            // 面积：bbox 宽×高（detect 通用；分割路径由子类覆盖为轮廓面积）
            pred.Area = pred.Width * pred.Height;

            // 灰度统计（bbox 目标；分割路径由子类覆盖用轮廓计算）
            ComputeBboxGrayStats(pred, gray);

            return pred;
        }

        /// <summary>
        /// 解析标准 YOLO 输出（非 end2end）。
        /// Output 0: [B, 4 + num_classes + 附加列, num_proposals]
        /// 附加列数量由 PostProcess 的 extraCount 传入（seg 模型为 proto 的 mask 系数个数），
        /// 用于 numClasses 推断与附加列读取守卫；proto 张量由子类 PostProcess 提取暂存，本类不接触。
        /// </summary>
        /// <param name="batchIndex">batch 槽位索引（定位该图在 batch 输出中的切片）</param>
        /// <param name="extraCount">附加列数量（0 即无附加列）</param>
        /// <param name="sourceImage">该图原始输入图像（透传给 ConstructResults 做灰度统计）</param>
        private List<Detection> ParseStandardOutput(
            IReadOnlyList<DenseTensor<float>> outputs,
            float scoreThreshold, float iouThreshold, LetterBoxParams lbParams, int batchIndex, int extraCount,
            Mat sourceImage)
        {
            var detections = new List<BboxDetection>();

            if (outputs.Count == 0) return ConstructResults(detections, lbParams, batchIndex, sourceImage);

            // 解析 Output 0: [B, N, num_proposals]（fp16 输出已由基类 batch 级转换为 float）
            var output0 = outputs[0];
            int numFeatures = (int)output0.Dimensions[1];    // 4 + num_classes + 附加列
            int numProposals = (int)output0.Dimensions[2];

            // 假设前 4 为 bbox, 第 5 为 objectness, 接着 num_classes 个 class scores, 最后 extraCount 个附加列
            // YOLOv8-seg 通常没有单独的 objectness，而是 4 + num_classes + mask_coeffs
            // 附加列数量 extraCount 由派生类 PostProcess 提取后传入（本类不读取 proto）

            // 推断 num_classes：优先使用模型元数据 names 的类别数（Ultralytics 导出），
            // 否则有附加列时 classes = numFeatures - 4 - extraCount；
            // 没有附加列时 classes = numFeatures - 4（所有后面的都是 class scores）
            int numClasses = _modelMetadata?.Names?.Count > 0
                ? _modelMetadata.Names.Count
                : (extraCount > 0 ? numFeatures - 4 - extraCount : numFeatures - 4);

            if (numClasses <= 0)
            {
                OnnxLog.Warn($"YOLO ONNX: 无法推断类别数。numFeatures={numFeatures}, extraCount={extraCount}");
                numClasses = numFeatures - 4;
            }

            var output0Data = output0.Buffer.Span;
            int batchOffset = batchIndex * numFeatures * numProposals;

            // LetterBox 逆变换参数
            float ratioW = (float)lbParams.Ratio.Width;
            float ratioH = (float)lbParams.Ratio.Height;
            float padLeft = lbParams.Left;
            float padTop = lbParams.Top;

            for (int p = 0; p < numProposals; p++)
            {
                // 读取 bbox（cx, cy, w, h，模型已输出 LetterBox 空间像素坐标）
                float cx = output0Data[batchOffset + 0 * numProposals + p];
                float cy = output0Data[batchOffset + 1 * numProposals + p];
                float bw = output0Data[batchOffset + 2 * numProposals + p];
                float bh = output0Data[batchOffset + 3 * numProposals + p];

                // 找到最佳类别
                float maxScore = 0;
                int bestClass = 0;
                for (int c = 0; c < numClasses; c++)
                {
                    float score = output0Data[batchOffset + (4 + c) * numProposals + p];
                    if (score > maxScore)
                    {
                        maxScore = score;
                        bestClass = c;
                    }
                }

                if (maxScore < scoreThreshold)
                    continue;

                // 转换为原始图像像素坐标（cx/cy/bw/bh 已是 LetterBox 空间像素坐标，直接去填充再缩放即可）
                float x1_target = cx - bw / 2;
                float y1_target = cy - bh / 2;
                float x2_target = cx + bw / 2;
                float y2_target = cy + bh / 2;

                float x1 = (x1_target - padLeft) / ratioW;
                float y1 = (y1_target - padTop) / ratioH;
                float x2 = (x2_target - padLeft) / ratioW;
                float y2 = (y2_target - padTop) / ratioH;

                // 读取附加列（seg 的 mask coefficients 等，暂存在 BboxDetection 中，NMS 后由子类统一消费）
                float[] extraData = null;
                if (extraCount > 0 && numFeatures >= 4 + numClasses + extraCount)
                {
                    extraData = new float[extraCount];
                    for (int m = 0; m < extraCount; m++)
                        extraData[m] = output0Data[batchOffset + (4 + numClasses + m) * numProposals + p];
                }

                detections.Add(new BboxDetection
                {
                    ClassId = bestClass,
                    ClassName = GetClassName(bestClass),
                    Confidence = maxScore,
                    X = x1,
                    Y = y1,
                    Width = x2 - x1,
                    Height = y2 - y1,
                    RawExtraData = extraData
                });
            }

            // NMS (Ultralytics-style max_wh offset trick)
            detections = AIUtils.NonMaxSuppression(detections, iouThreshold);

            // 附加数据处理（mask 解码等）由子类重写 ConstructResults 完成
            return ConstructResults(detections, lbParams, batchIndex, sourceImage);
        }

        /// <summary>
        /// 解析 nms=true 导出的模型输出（ONNX 图已内置 NMS，输出为已过滤结果，无需外部 NMS）。
        /// Output 0: [B, max_det, 4 + 1 + 1 + 附加列]
        ///   每行 = [x1, y1, x2, y2, score, class_id, 附加列...]（LetterBox 空间像素坐标，未用行全 0）
        ///   bbox 为 xyxy 形式：NMSModel.forward 中先 xywh2xyxy 再 NMS，输出保留转换后的框
        /// </summary>
        /// <param name="batchIndex">batch 槽位索引（定位该图在 batch 输出中的切片）</param>
        /// <param name="extraCount">附加列数量（0 即无附加列）</param>
        /// <param name="sourceImage">该图原始输入图像（透传给 ConstructResults 做灰度统计）</param>
        private List<Detection> ParseNmsOutput(
            IReadOnlyList<DenseTensor<float>> outputs,
            float scoreThreshold, LetterBoxParams lbParams, int batchIndex, int extraCount,
            Mat sourceImage)
        {
            var detections = new List<BboxDetection>();

            if (outputs.Count == 0) return ConstructResults(detections, lbParams, batchIndex, sourceImage);

            var output0 = outputs[0];
            var dims = output0.Dimensions;
            int maxDet = (int)dims[1];
            int numFeatures = (int)dims[2];   // 4 + 1 + 1 + 附加列

            var data = output0.Buffer.Span;
            int batchOffset = batchIndex * maxDet * numFeatures;

            // LetterBox 逆变换参数
            float ratioW = (float)lbParams.Ratio.Width;
            float ratioH = (float)lbParams.Ratio.Height;
            float padLeft = lbParams.Left;
            float padTop = lbParams.Top;

            for (int i = 0; i < maxDet; i++)
            {
                int baseIdx = batchOffset + i * numFeatures;
                // 行布局：[x1, y1, x2, y2, score, class_id, 附加列...]；未用行 score 为 0，自动跳过
                float score = data[baseIdx + 4];
                if (score < scoreThreshold)
                    continue;

                int classId = (int)data[baseIdx + 5];

                // bbox 为 xyxy 形式（图内 NMS 前已由 xywh 转换），LetterBox 空间像素坐标，去填充再缩放回原图
                float x1 = (data[baseIdx + 0] - padLeft) / ratioW;
                float y1 = (data[baseIdx + 1] - padTop) / ratioH;
                float x2 = (data[baseIdx + 2] - padLeft) / ratioW;
                float y2 = (data[baseIdx + 3] - padTop) / ratioH;

                // 读取附加列（seg 的 mask coefficients 等，暂存在 BboxDetection 中，由子类统一消费）
                float[] extraData = null;
                if (extraCount > 0 && numFeatures >= 6 + extraCount)
                {
                    extraData = new float[extraCount];
                    for (int m = 0; m < extraCount; m++)
                        extraData[m] = data[baseIdx + 6 + m];
                }

                detections.Add(new BboxDetection
                {
                    ClassId = classId,
                    ClassName = GetClassName(classId),
                    Confidence = score,
                    X = x1,
                    Y = y1,
                    Width = x2 - x1,
                    Height = y2 - y1,
                    RawExtraData = extraData
                });
            }

            // 图内已做 NMS，无需外部 NMS；附加数据处理由子类重写 ConstructResults 完成
            return ConstructResults(detections, lbParams, batchIndex, sourceImage);
        }

        /// <summary>
        /// 解析端到端模型输出（内置 NMS + mask 解码）。
        /// Output 格式: [B, N, M] 每行 [left, top, right, bottom, score, class_id, mask_points...]
        /// 输出坐标为 LetterBox 空间，需逆变换到原图。
        /// mask 点原始值暂存 RawExtraData（LetterBox 空间），由子类 ConstructResults 逆变换消费。
        /// </summary>
        /// <param name="batchIndex">batch 槽位索引（定位该图在 batch 输出中的切片）</param>
        /// <param name="sourceImage">该图原始输入图像（透传给 ConstructResults 做灰度统计）</param>
        private List<Detection> ParseEndToEndOutput(
            IReadOnlyList<DenseTensor<float>> outputs,
            float scoreThreshold, LetterBoxParams lbParams, int batchIndex,
            Mat sourceImage)
        {
            var detections = new List<BboxDetection>();

            if (outputs.Count == 0) return ConstructResults(detections, lbParams, batchIndex, sourceImage);

            var output = outputs[0];
            var dims = output.Dimensions;
            int numDetections = (int)dims[1];
            int numFeatures = (int)dims[2];

            var data = output.Buffer.Span;
            int batchOffset = batchIndex * numDetections * numFeatures;

            // LetterBox 逆变换参数
            float ratioW = (float)lbParams.Ratio.Width;
            float ratioH = (float)lbParams.Ratio.Height;
            float padLeft = lbParams.Left;
            float padTop = lbParams.Top;

            for (int i = 0; i < numDetections; i++)
            {
                int baseIdx = batchOffset + i * numFeatures;
                float score = data[baseIdx + 4];
                if (score < scoreThreshold) continue;

                int classId = (int)data[baseIdx + 5];

                // 模型输出坐标在 LetterBox 空间，映射回原图
                float x1_lb = data[baseIdx + 0];
                float y1_lb = data[baseIdx + 1];
                float x2_lb = data[baseIdx + 2];
                float y2_lb = data[baseIdx + 3];

                float x1 = (x1_lb - padLeft) / ratioW;
                float y1 = (y1_lb - padTop) / ratioH;
                float x2 = (x2_lb - padLeft) / ratioW;
                float y2 = (y2_lb - padTop) / ratioH;

                var pred = new BboxDetection
                {
                    ClassId = classId,
                    ClassName = GetClassName(classId),
                    Confidence = score,
                    X = x1,
                    Y = y1,
                    Width = x2 - x1,
                    Height = y2 - y1
                };

                // 解析 mask 点（剩余的特征列，LetterBox 空间原始值），
                // 暂存 RawExtraData，由子类 ConstructResults 逆变换并构造轮廓
                int maskPointCount = numFeatures - 6;
                if (maskPointCount >= 6) // 至少 3 个点 (x, y 对)
                {
                    var rawPoints = new float[maskPointCount];
                    for (int p = 0; p < maskPointCount; p++)
                        rawPoints[p] = data[baseIdx + 6 + p];
                    pred.RawExtraData = rawPoints;
                }

                detections.Add(pred);
            }

            return ConstructResults(detections, lbParams, batchIndex, sourceImage);
        }

        /// <summary>
        /// 将源图转为灰度：3 通道时转换写入 buffer 并返回 buffer（调用方负责释放），
        /// 单通道时只读复用源图（不转移 Mat 所有权，调用方不得释放源图）。
        /// </summary>
        internal static Mat ToGray(Mat sourceImage, Mat buffer)
        {
            if (sourceImage.Channels() == 3)
            {
                Cv2.CvtColor(sourceImage, buffer, ColorConversionCodes.BGR2GRAY);
                return buffer;
            }
            return sourceImage;
        }

        /// <summary>
        /// 计算 bbox 目标的灰度统计（AvgGrayValue 与 Contrast），基于原始输入灰度图：
        /// 目标 = bbox；周围环境窗口 = bbox 外扩 margin 的外扩矩形（margin = max(3, bbox 短边/4)，随目标尺寸自适应），
        /// 环境 = 外扩矩形 − bbox 环带。
        /// 对比度 = |目标均值 − 环境均值|；区域缺失或计算失败时保留默认值 0。
        /// 分割目标（轮廓内部）的灰度统计由 <see cref="YoloOnnxSegmentInferencer"/> 计算。
        /// </summary>
        /// <param name="det">检测目标（坐标在原图空间）</param>
        /// <param name="gray">整幅灰度图（与原图同尺寸）</param>
        internal static void ComputeBboxGrayStats(BboxDetection det, Mat gray)
        {
            int roiX = Math.Max(0, (int)det.X);
            int roiY = Math.Max(0, (int)det.Y);
            int roiW = Math.Min((int)det.Width, gray.Width - roiX);
            int roiH = Math.Min((int)det.Height, gray.Height - roiY);
            if (roiW <= 0 || roiH <= 0)
                return;

            try
            {
                using var roi = new Mat(gray, new OpenCvSharp.Rect(roiX, roiY, roiW, roiH));

                // bbox 均值（目标均值，环带均值计算也需要）
                Cv2.MeanStdDev(roi, out var bboxMean, out _);

                // 外扩矩形（周围环境窗口）：bbox 外扩 margin，margin 取 bbox 短边的 1/4
                // （最小 3px），随目标尺寸自适应
                int margin = Math.Max(3, (int)Math.Round(Math.Min(roiW, roiH) / 4.0));
                int outX = Math.Max(0, roiX - margin);
                int outY = Math.Max(0, roiY - margin);
                int outX2 = Math.Min(gray.Width, roiX + roiW + margin);
                int outY2 = Math.Min(gray.Height, roiY + roiH + margin);
                int outW = outX2 - outX;
                int outH = outY2 - outY;

                // 目标 = bbox，周围环境 = 外扩矩形 − bbox 环带
                det.AvgGrayValue = bboxMean.Val0;

                double ringArea = (double)outW * outH - roiW * roiH;
                det.Contrast = 0;
                if (ringArea > 0)
                {
                    using var outerRoi = new Mat(gray, new OpenCvSharp.Rect(outX, outY, outW, outH));
                    Cv2.MeanStdDev(outerRoi, out var outerMean, out _);
                    double ringMean = (outerMean.Val0 * outW * outH - bboxMean.Val0 * roiW * roiH) / ringArea;
                    det.Contrast = Math.Abs(bboxMean.Val0 - ringMean);
                }
            }
            catch
            {
                // ROI 计算失败时保留默认值 0
            }
        }
    }
}
