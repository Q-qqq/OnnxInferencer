using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// YOLO ONNX 语义分割推理提供者。
    /// 对齐 OpenLY/Ultralytics <c>SemanticSegmentationPredictor</c>：
    /// 输出为逐像素类别图（可选置信度图），再按前景类提外轮廓为 <see cref="SegmentDetection"/>。
    /// 支持可选切片：调用方 <see cref="SliceOptions"/> 优先于模型 metadata 的 slice 参数。
    /// </summary>
    public class YoloOnnxSemanticInferencer : AIOnnxInferenceBase
    {
        protected override string LogPrefix => "YOLO Semantic ONNX";

        // 切片路径：PostProcess 只解码 class/conf 图，不提轮廓
        private bool _emitClassMaps;
        private readonly List<Mat> _pendingClassMaps = new();
        private readonly List<Mat> _pendingConfMaps = new();

        /// <summary>
        /// 运行语义分割批量推理，返回按输入顺序对齐的逐图检测列表
        /// （元素为 <see cref="SegmentDetection"/>）。背景/ignore 不产出目标。
        /// </summary>
        /// <param name="inputMats">原始输入图像列表</param>
        /// <param name="slice">调用方切片参数；null 时若模型 metadata.slice=true 则用模型参数，否则不切片</param>
        /// <param name="ct">取消令牌</param>
        public List<List<Detection>> Run(List<Mat> inputMats, CancellationToken ct, SliceOptions slice = null)
        {
            var resolved = ResolveSliceOptions(slice);
            if (resolved == null)
                return RunOnnx(inputMats, ct);
            return RunSliced(inputMats, resolved, ct);
        }

        /// <summary>
        /// 切片推理：各切片解码 class/conf 图 → 拼回原图 → 提轮廓。
        /// </summary>
        private List<List<Detection>> RunSliced(List<Mat> inputMats, SliceOptions options, CancellationToken ct)
        {
            var (sliceW, sliceH) = ResolveSliceSize(options);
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

                    ClearPendingMaps();
                    _emitClassMaps = true;
                    try
                    {
                        // 触发 PostProcess 填充 _pendingClassMaps / _pendingConfMaps
                        _ = RunOnnx(crops, ct);
                    }
                    finally
                    {
                        _emitClassMaps = false;
                    }

                    if (_pendingClassMaps.Count != windows.Count)
                    {
                        throw new InvalidOperationException(
                            $"语义切片 class map 数量与窗口不一致：maps={_pendingClassMaps.Count}, windows={windows.Count}");
                    }

                    bool hasConf = _pendingConfMaps.Count == _pendingClassMaps.Count
                        && _pendingConfMaps.All(m => m != null);
                    var (mergedClass, mergedConf) = SliceOps.MergeSemanticClassMaps(
                        _pendingClassMaps, windows, oriH, oriW,
                        hasConf ? _pendingConfMaps : null);

                    try
                    {
                        allResults.Add(BuildDetectionsFromMaps(mergedClass, mergedConf, src));
                    }
                    finally
                    {
                        mergedClass?.Dispose();
                        mergedConf?.Dispose();
                    }
                }
                finally
                {
                    foreach (var c in crops)
                        c?.Dispose();
                    ClearPendingMaps();
                }
            }

            return allResults;
        }

        private void ClearPendingMaps()
        {
            foreach (var m in _pendingClassMaps)
                m?.Dispose();
            _pendingClassMaps.Clear();
            foreach (var m in _pendingConfMaps)
                m?.Dispose();
            _pendingConfMaps.Clear();
        }

        /// <summary>
        /// 后处理：解码类别图（与可选置信度图），再提轮廓；
        /// 切片模式下只暂存 class/conf 图。
        /// </summary>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount = 0)
        {
            DecodeSemanticMaps(outputs, lbParams, batchIndex, out Mat classMap, out Mat confMap);
            try
            {
                if (_emitClassMaps)
                {
                    _pendingClassMaps.Add(classMap);
                    _pendingConfMaps.Add(confMap); // 可为 null
                    classMap = null;
                    confMap = null;
                    return new List<Detection>();
                }

                return BuildDetectionsFromMaps(classMap, confMap, sourceImage);
            }
            finally
            {
                classMap?.Dispose();
                confMap?.Dispose();
            }
        }

        /// <summary>
        /// 解码语义输出为原图尺寸的类别图（CV_8UC1）与可选置信度图（CV_32FC1）。
        /// 支持 [B,nc,H,W] / [B,H,W,nc] logits 与 [B,H,W] 烘焙类别图。
        /// </summary>
        private void DecodeSemanticMaps(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            out Mat classMap,
            out Mat confMap)
        {
            classMap = null;
            confMap = null;
            if (outputs == null || outputs.Count == 0)
            {
                classMap = new Mat(lbParams.OrigShape.Height, lbParams.OrigShape.Width,
                    MatType.CV_8UC1, Scalar.All(0));
                return;
            }

            var output = outputs[0];
            var dimSpan = output.Dimensions;
            var dims = new int[dimSpan.Length];
            for (int i = 0; i < dimSpan.Length; i++)
                dims[i] = (int)dimSpan[i];
            int modelH = lbParams.NewShape.Height;
            int modelW = lbParams.NewShape.Width;
            int origH = lbParams.OrigShape.Height;
            int origW = lbParams.OrigShape.Width;
            int top = lbParams.Top;
            int left = lbParams.Left;
            int unpadH = lbParams.NewUnpad.Height;
            int unpadW = lbParams.NewUnpad.Width;

            if (dims.Length == 3)
            {
                // 烘焙类别图 [B, H, W]
                int h = (int)dims[1];
                int w = (int)dims[2];
                using var raw = ExtractBatchHw(output, batchIndex, h, w);
                using var atModel = ResizeNearestTo(raw, modelH, modelW);
                using var cropped = CropLetterBoxContent(atModel, top, left, unpadH, unpadW);
                classMap = ResizeNearestTo(cropped, origH, origW);
                // 烘焙图无 logits，无置信度
                return;
            }

            if (dims.Length != 4)
            {
                classMap = new Mat(origH, origW, MatType.CV_8UC1, Scalar.All(0));
                return;
            }

            // 判断 NCHW [B,C,H,W] 还是 NHWC [B,H,W,C]
            bool nhwc = IsNhwcLayout(dims);
            int nc, oh, ow;
            if (nhwc)
            {
                oh = (int)dims[1];
                ow = (int)dims[2];
                nc = (int)dims[3];
            }
            else
            {
                nc = (int)dims[1];
                oh = (int)dims[2];
                ow = (int)dims[3];
            }

            if (nc <= 0 || oh <= 0 || ow <= 0)
            {
                classMap = new Mat(origH, origW, MatType.CV_8UC1, Scalar.All(0));
                return;
            }

            // 提取该 batch 的 logits 到 [nc, H, W] 平面列表
            var channelMats = ExtractBatchChannels(output, batchIndex, nc, oh, ow, nhwc);
            try
            {
                // 双线性放大到 LetterBox 输入尺寸
                if (oh != modelH || ow != modelW)
                {
                    for (int c = 0; c < nc; c++)
                    {
                        var resized = new Mat();
                        Cv2.Resize(channelMats[c], resized, new Size(modelW, modelH), 0, 0,
                            InterpolationFlags.Linear);
                        channelMats[c].Dispose();
                        channelMats[c] = resized;
                    }
                }

                // 裁掉 LetterBox padding
                for (int c = 0; c < nc; c++)
                {
                    var cropped = CropLetterBoxContent(channelMats[c], top, left, unpadH, unpadW);
                    channelMats[c].Dispose();
                    channelMats[c] = cropped;
                }

                // 双线性放大到原图
                for (int c = 0; c < nc; c++)
                {
                    if (channelMats[c].Rows == origH && channelMats[c].Cols == origW)
                        continue;
                    var resized = new Mat();
                    Cv2.Resize(channelMats[c], resized, new Size(origW, origH), 0, 0,
                        InterpolationFlags.Linear);
                    channelMats[c].Dispose();
                    channelMats[c] = resized;
                }

                classMap = new Mat(origH, origW, MatType.CV_8UC1);
                confMap = new Mat(origH, origW, MatType.CV_32FC1);

                if (nc == 1)
                {
                    // 单通道：sigmoid 分数，类别 = logit > 0
                    unsafe
                    {
                        for (int y = 0; y < origH; y++)
                        {
                            float* logitRow = (float*)channelMats[0].Ptr(y);
                            byte* clsRow = (byte*)classMap.Ptr(y);
                            float* confRow = (float*)confMap.Ptr(y);
                            for (int x = 0; x < origW; x++)
                            {
                                float logit = logitRow[x];
                                clsRow[x] = logit > 0 ? (byte)1 : (byte)0;
                                confRow[x] = 1f / (1f + (float)Math.Exp(-logit));
                            }
                        }
                    }
                }
                else
                {
                    // Softmax + argmax（流式按像素，避免整幅额外分配）
                    unsafe
                    {
                        var logits = new float[nc];
                        var channelRowPtrs = new IntPtr[nc];
                        for (int y = 0; y < origH; y++)
                        {
                            for (int c = 0; c < nc; c++)
                                channelRowPtrs[c] = channelMats[c].Ptr(y);
                            byte* clsRow = (byte*)classMap.Ptr(y);
                            float* confRow = (float*)confMap.Ptr(y);

                            for (int x = 0; x < origW; x++)
                            {
                                float maxLogit = float.NegativeInfinity;
                                for (int c = 0; c < nc; c++)
                                {
                                    logits[c] = ((float*)channelRowPtrs[c])[x];
                                    if (logits[c] > maxLogit)
                                        maxLogit = logits[c];
                                }

                                float sum = 0;
                                for (int c = 0; c < nc; c++)
                                {
                                    logits[c] = (float)Math.Exp(logits[c] - maxLogit);
                                    sum += logits[c];
                                }

                                int best = 0;
                                float bestP = logits[0] / sum;
                                for (int c = 1; c < nc; c++)
                                {
                                    float p = logits[c] / sum;
                                    if (p > bestP)
                                    {
                                        bestP = p;
                                        best = c;
                                    }
                                }

                                clsRow[x] = best <= 255 ? (byte)best : (byte)255;
                                confRow[x] = bestP;
                            }
                        }
                    }
                }
            }
            finally
            {
                foreach (var m in channelMats)
                    m?.Dispose();
            }
        }

        /// <summary>
        /// 从类别图提前景外轮廓为 SegmentDetection；置信度为轮廓内该类像素概率均值。
        /// </summary>
        internal List<Detection> BuildDetectionsFromMaps(Mat classMap, Mat confMap, Mat sourceImage)
        {
            var results = new List<Detection>();
            if (classMap == null || classMap.Empty())
                return results;

            int h = classMap.Rows;
            int w = classMap.Cols;

            // 收集前景类别（排除 0 背景与 255 ignore）
            var classIds = new HashSet<int>();
            unsafe
            {
                for (int y = 0; y < h; y++)
                {
                    byte* row = (byte*)classMap.Ptr(y);
                    for (int x = 0; x < w; x++)
                    {
                        byte v = row[x];
                        if (v != 0 && v != 255)
                            classIds.Add(v);
                    }
                }
            }

            if (classIds.Count == 0)
                return results;

            using var grayBuf = new Mat();
            Mat gray = YoloOnnxBboxInferencer.ToGray(sourceImage, grayBuf);

            foreach (int classId in classIds.OrderBy(c => c))
            {
                using var binary = new Mat();
                Cv2.Compare(classMap, new Scalar(classId), binary, CmpTypes.EQ);

                Cv2.FindContours(binary, out Point[][] contours, out _,
                    RetrievalModes.External, ContourApproximationModes.ApproxSimple);
                if (contours == null || contours.Length == 0)
                    continue;

                string className = GetClassName(classId);
                foreach (var cnt in contours)
                {
                    if (cnt == null || cnt.Length < 3)
                        continue;

                    float conf = ContourMeanScore(confMap, binary, cnt);
                    var br = Cv2.BoundingRect(cnt);
                    var contour = cnt.Select(p => new Point2f(p.X, p.Y)).ToList();

                    var seg = new SegmentDetection
                    {
                        ClassId = classId,
                        ClassName = className,
                        Confidence = conf,
                        X = br.X,
                        Y = br.Y,
                        Width = br.Width,
                        Height = br.Height,
                        MaskContour = contour
                    };

                    // 周长
                    seg.PerimeterPixels = Cv2.ArcLength(cnt, true);

                    // 局部二值掩码用于骨架长度
                    using var localMask = new Mat(br.Height, br.Width, MatType.CV_8UC1, Scalar.All(0));
                    var localPts = cnt.Select(p => new Point(p.X - br.X, p.Y - br.Y)).ToArray();
                    Cv2.DrawContours(localMask, new[] { localPts }, -1, Scalar.White, -1);

                    YoloOnnxSegmentInferencer.ComputeContourFeatures(
                        seg, contour, localMask, new Point2f(br.X, br.Y));
                    YoloOnnxSegmentInferencer.ComputeContourGrayStats(seg, gray);
                    results.Add(seg);
                }
            }

            return results;
        }

        private string GetClassName(int classId)
        {
            if (_modelMetadata?.Names != null && _modelMetadata.Names.TryGetValue(classId, out var name))
                return name;
            return classId.ToString();
        }

        /// <summary>轮廓内、且属于该类别的像素分数平均值；无分数图时返回 1。</summary>
        private static float ContourMeanScore(Mat confMap, Mat binary, Point[] cnt)
        {
            if (confMap == null || confMap.Empty() || cnt == null || cnt.Length < 3)
                return 1f;

            var br = Cv2.BoundingRect(cnt);
            if (br.Width <= 0 || br.Height <= 0)
                return 1f;

            using var local = new Mat(br.Height, br.Width, MatType.CV_8UC1, Scalar.All(0));
            var shifted = cnt.Select(p => new Point(p.X - br.X, p.Y - br.Y)).ToArray();
            Cv2.DrawContours(local, new[] { shifted }, -1, Scalar.White, -1);

            using var binRoi = new Mat(binary, br);
            using var selected = new Mat();
            Cv2.BitwiseAnd(local, binRoi, selected);
            int count = Cv2.CountNonZero(selected);
            if (count <= 0)
                return 1f;

            using var confRoi = new Mat(confMap, br);
            Cv2.MeanStdDev(confRoi, out var mean, out _, selected);
            return (float)mean.Val0;
        }

        private static bool IsNhwcLayout(int[] dims)
        {
            // NHWC: dims[3] 像通道（较小），dims[1]/[2] 像空间
            int d1 = dims[1], d2 = dims[2], d3 = dims[3];
            if (d3 > 0 && d3 <= 256 && d1 > 4 && d2 > 4 && d3 < d1 && d3 < d2)
                return true;
            return false;
        }

        private static Mat ExtractBatchHw(DenseTensor<float> tensor, int batchIndex, int h, int w)
        {
            using var mat = new Mat(h, w, MatType.CV_32FC1);
            var span = tensor.Buffer.Span;
            int offset = batchIndex * h * w;
            unsafe
            {
                for (int y = 0; y < h; y++)
                {
                    float* row = (float*)mat.Ptr(y);
                    int rowOff = offset + y * w;
                    for (int x = 0; x < w; x++)
                        row[x] = span[rowOff + x];
                }
            }

            // 烘焙类别图可能是 float 存的整数 ID
            var result = new Mat();
            mat.ConvertTo(result, MatType.CV_8UC1);
            return result;
        }

        private static List<Mat> ExtractBatchChannels(
            DenseTensor<float> tensor, int batchIndex, int nc, int h, int w, bool nhwc)
        {
            var channels = new List<Mat>(nc);
            var span = tensor.Buffer.Span;
            int plane = h * w;

            for (int c = 0; c < nc; c++)
            {
                var mat = new Mat(h, w, MatType.CV_32FC1);
                unsafe
                {
                    if (!nhwc)
                    {
                        int offset = batchIndex * nc * plane + c * plane;
                        for (int y = 0; y < h; y++)
                        {
                            float* row = (float*)mat.Ptr(y);
                            int rowOff = offset + y * w;
                            for (int x = 0; x < w; x++)
                                row[x] = span[rowOff + x];
                        }
                    }
                    else
                    {
                        int batchOff = batchIndex * plane * nc;
                        for (int y = 0; y < h; y++)
                        {
                            float* row = (float*)mat.Ptr(y);
                            for (int x = 0; x < w; x++)
                                row[x] = span[batchOff + (y * w + x) * nc + c];
                        }
                    }
                }
                channels.Add(mat);
            }

            return channels;
        }

        private static Mat CropLetterBoxContent(Mat src, int top, int left, int unpadH, int unpadW)
        {
            int x = Math.Max(0, left);
            int y = Math.Max(0, top);
            int cw = Math.Min(unpadW, src.Cols - x);
            int ch = Math.Min(unpadH, src.Rows - y);
            if (cw <= 0 || ch <= 0)
                return src.Clone();
            using var roi = new Mat(src, new Rect(x, y, cw, ch));
            return roi.Clone();
        }

        private static Mat ResizeNearestTo(Mat src, int h, int w)
        {
            if (src.Rows == h && src.Cols == w)
                return src.Clone();
            var dst = new Mat();
            Cv2.Resize(src, dst, new Size(w, h), 0, 0, InterpolationFlags.Nearest);
            return dst;
        }

        public override void Dispose()
        {
            ClearPendingMaps();
            base.Dispose();
        }
    }
}
