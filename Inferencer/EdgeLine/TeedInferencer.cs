using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// TEED（Tiny and Efficient Edge Detector）推理器。
    /// 输入为 BGR 三通道、减去 BIPED 均值（不除以 255）；输出融合边缘 logits，
    /// 按官方测试做 sigmoid 得到边缘概率。概率映射成与 DeepLSD 同口径的距离场
    /// （df = (1−p)×5），方向取边缘图梯度的法向，再交给 LSD 与 <see cref="LineFilter"/>。
    /// 模型空间尺寸必须是 4 的倍数，否则多尺度特征拼接会失败或输出尺寸错位。
    /// </summary>
    public sealed class TeedInferencer : AIOnnxInferenceBase, IDisposable
    {
        /// <summary>输入边长对齐。与导出图的两次 stride-2 对齐。</summary>
        public const int InputAlignment = 4;

        /// <summary>输入最小边长。更小的图也能跑，但边缘没有可用分辨率。</summary>
        public const int InputMinSize = 32;

        // 训练均值，OpenCV BGR 顺序。来自 TEED dataset.py 的 BIPED_mean。
        private const float MeanB = 103.939f;
        private const float MeanG = 116.779f;
        private const float MeanR = 123.68f;

        private readonly object _sync = new object();
        private readonly Mat[] _channelBufs = new Mat[3];
        private readonly List<Mat> _bgrBufs = new List<Mat>();

        private int _maxInputWidth;
        private int _maxInputHeight;
        private string _loadedPath;
        private Driver _loadedProvider;
        private bool _cudaUnavailable;

        private DenseTensor<float> _inputTensor;
        private float[] _lastProbability;
        private int _lastWidth;
        private int _lastHeight;
        private bool _disposed;

        protected override string LogPrefix => "TEED ONNX";

        /// <summary>边缘推理不需要预处理快照。</summary>
        protected override bool CapturePreprocessedSnapshot => false;

        /// <summary>模型是否已加载。</summary>
        public bool IsLoaded => HasSession;

        /// <summary>实际使用的执行设备描述。</summary>
        public string DeviceInfo { get; private set; } = string.Empty;

        /// <summary>最近一次推理耗时（毫秒，不含预处理）。</summary>
        public double LastInferenceMs => InferenceMs;

        /// <summary>最近一次预处理耗时（毫秒）。</summary>
        public double LastPreprocessMs => PreprocessMs;

        /// <summary>
        /// 加载模型；路径、输入尺寸上限与设备未变化时复用会话。
        /// </summary>
        public void LoadModel(string modelPath, Driver provider, int inputWidth, int inputHeight,
            int warmUpWidth, int warmUpHeight, out string deviceInfo)
        {
            if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
                throw new FileNotFoundException("TEED 模型不存在: " + modelPath);
            if (inputWidth <= 0 || inputHeight <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputWidth), "模型输入尺寸必须大于 0");

            lock (_sync)
            {
                ThrowIfDisposed();

                int maxW = AlignDown(inputWidth);
                int maxH = AlignDown(inputHeight);
                if (maxW < InputMinSize) maxW = InputMinSize;
                if (maxH < InputMinSize) maxH = InputMinSize;

                bool configChanged = !string.Equals(_loadedPath, modelPath, StringComparison.OrdinalIgnoreCase)
                                     || _maxInputWidth != maxW
                                     || _maxInputHeight != maxH;
                if (configChanged)
                    _cudaUnavailable = false;

                _maxInputWidth = maxW;
                _maxInputHeight = maxH;

                int warmW = warmUpWidth > 0 ? ResolveInputSize(warmUpWidth, maxW) : maxW;
                int warmH = warmUpHeight > 0 ? ResolveInputSize(warmUpHeight, maxH) : maxH;

                Driver effective = provider == Driver.CUDA && _cudaUnavailable ? Driver.CPU : provider;
                if (HasSession && !configChanged && _loadedProvider == effective)
                {
                    deviceInfo = DeviceInfo;
                    base.Initialize(modelPath, effective, out _, warmW, warmH, 1);
                    return;
                }

                ResetSession();
                _loadedPath = modelPath;
                ClearLastEdge();

                Driver actual = base.Initialize(modelPath, effective, out deviceInfo, warmW, warmH, warmUpBatch: 1);
                _loadedProvider = actual;
                if (effective == Driver.CUDA && actual != Driver.CUDA)
                    _cudaUnavailable = true;

                DeviceInfo = string.IsNullOrEmpty(deviceInfo)
                    ? (actual == Driver.CUDA ? "CUDA GPU (device 0)" : "CPU")
                    : deviceInfo;
            }
        }

        /// <summary>
        /// 按裁图边长和界面上限决定模型输入：对齐 4，下限 32，超过上限截断。
        /// </summary>
        public static int ResolveInputSize(int size, int maxSize)
        {
            int cappedMax = AlignDown(maxSize);
            if (cappedMax < InputMinSize)
                cappedMax = InputMinSize;

            if (size >= cappedMax)
                return cappedMax;
            if (size <= InputMinSize)
                return InputMinSize;
            return AlignUp(size);
        }

        private static int AlignDown(int size)
        {
            if (size < InputAlignment)
                return 0;
            return (size / InputAlignment) * InputAlignment;
        }

        private static int AlignUp(int size)
        {
            if (size <= InputMinSize)
                return InputMinSize;
            return ((size + InputAlignment - 1) / InputAlignment) * InputAlignment;
        }

        /// <summary>
        /// 推理并完成 LSD 提线与后处理。调用前需先 <see cref="LoadModel"/>。
        /// </summary>
        public DeepLsdLineResult DetectLines(Mat gray, DeepLsdLineOptions options, CancellationToken cancellationToken)
        {
            if (options == null)
                options = new DeepLsdLineOptions();
            if (gray == null || gray.Empty())
                throw new ArgumentException("输入图像为空", nameof(gray));

            lock (_sync)
            {
                ThrowIfDisposed();
                if (!HasSession)
                    throw new InvalidOperationException("TEED 模型尚未加载，请先调用 LoadModel()");

                cancellationToken.ThrowIfCancellationRequested();

                Mat gray8 = null;
                try
                {
                    gray8 = (gray.Channels() == 1 && gray.Depth() == MatType.CV_8U)
                        ? gray
                        : ConvertToGray8(gray);

                    ClearLastEdge();
                    RunOnnx(new List<Mat> { gray8 }, cancellationToken);

                    if (_lastProbability == null || _lastWidth <= 0 || _lastHeight <= 0)
                    {
                        return new DeepLsdLineResult { Error = "TEED 输出张量解析失败" };
                    }

                    var fieldWatch = System.Diagnostics.Stopwatch.StartNew();
                    var fieldMap = BuildFieldMap(_lastProbability, _lastWidth, _lastHeight);
                    FieldMapBuilder.Build(
                        gray8,
                        fieldMap,
                        options,
                        out var gradientNorm,
                        out var gradientAngle,
                        out var resizedDistanceField,
                        out var resizedLineLevel,
                        out var gradientX,
                        out var gradientY);
                    double fieldMs = fieldWatch.Elapsed.TotalMilliseconds;

                    const int MinimumCandidateCount = 500;
                    int candidateLimit = Math.Max(MinimumCandidateCount, options.MaxLineCount * 5);
                    var lsdWatch = System.Diagnostics.Stopwatch.StartNew();
                    string lsdError = LsdNative.TryDetect(
                        ToFloatArray(gray8),
                        gradientNorm,
                        gradientAngle,
                        gray8.Width,
                        gray8.Height,
                        candidateLimit,
                        out var rawLines);
                    double lsdMs = lsdWatch.Elapsed.TotalMilliseconds;

                    if (lsdError != null)
                    {
                        return new DeepLsdLineResult
                        {
                            FieldMap = fieldMap,
                            Error = lsdError,
                            FieldMs = fieldMs,
                            LsdMs = lsdMs
                        };
                    }

                    var lines = LineFilter.Process(
                        rawLines,
                        resizedDistanceField,
                        resizedLineLevel,
                        gradientX,
                        gradientY,
                        gray8.Width,
                        gray8.Height,
                        options,
                        out int matchedCount);

                    return new DeepLsdLineResult
                    {
                        Lines = lines,
                        FieldMap = fieldMap,
                        CandidateCount = rawLines == null ? 0 : rawLines.Length,
                        FilteredCount = matchedCount,
                        FieldMs = fieldMs,
                        LsdMs = lsdMs
                    };
                }
                finally
                {
                    if (!ReferenceEquals(gray8, gray))
                        gray8?.Dispose();
                }
            }
        }

        protected override void ResolveCommonInputSize(List<Mat> inputMats, out int commonW, out int commonH)
        {
            if (_modelMetadata?.IsDynamic == true && _maxInputWidth > 0 && _maxInputHeight > 0)
            {
                commonW = 0;
                commonH = 0;
                foreach (var mat in inputMats)
                {
                    commonW = Math.Max(commonW, ResolveInputSize(mat.Width, _maxInputWidth));
                    commonH = Math.Max(commonH, ResolveInputSize(mat.Height, _maxInputHeight));
                }
                return;
            }

            if (_modelMetadata?.IsDynamic != true)
            {
                commonW = _modelInputWidth;
                commonH = _modelInputHeight;
                return;
            }

            base.ResolveCommonInputSize(inputMats, out commonW, out commonH);
        }

        /// <summary>直接拉伸到目标尺寸，不加 LetterBox 灰边。</summary>
        protected override LetterBoxParams FitToInput(Mat src, int targetWidth, int targetHeight, int index, out Mat result)
        {
            var finalBuf = GetOrCreateBuf(_lbFinalBufs, index, targetHeight, targetWidth, src.Type());
            Cv2.Resize(src, finalBuf, new Size(targetWidth, targetHeight), 0, 0, InterpolationFlags.Linear);
            result = finalBuf;
            return new LetterBoxParams
            {
                OrigShape = (src.Height, src.Width),
                NewShape = (targetHeight, targetWidth),
                Ratio = ((double)targetWidth / src.Width, (double)targetHeight / src.Height),
                NewUnpad = (targetWidth, targetHeight),
                Top = 0,
                Bottom = 0,
                Left = 0,
                Right = 0
            };
        }

        /// <summary>
        /// BGR 减均值后按 NCHW 填入张量。基类默认的 /255 与 BGR→RGB 会把边缘压没。
        /// </summary>
        protected override NamedOnnxValue[] PreProcess(List<Mat> inputMats, out List<LetterBoxParams> lbParamsList)
        {
            ResolveCommonInputSize(inputMats, out int commonW, out int commonH);
            lbParamsList = new List<LetterBoxParams>(inputMats.Count);

            var bgrMats = new List<Mat>(inputMats.Count);
            for (int i = 0; i < inputMats.Count; i++)
            {
                var lb = FitToInput(inputMats[i], commonW, commonH, i, out Mat resized);
                lbParamsList.Add(lb);
                bgrMats.Add(ToBgr(resized, i));
            }

            var tensor = GetOrCreateInput(inputMats.Count, commonH, commonW);
            for (int i = 0; i < bgrMats.Count; i++)
                FillBgrMean(bgrMats[i], tensor, i);

            ReportInputShape(inputMats.Count, 3, commonH, commonW);
            return new[] { NamedOnnxValue.CreateFromTensor(_inputNodeName, tensor) };
        }

        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            if (outputs == null || outputs.Count < 1 || outputs[0] == null)
                throw new InvalidOperationException("TEED 输出张量解析失败");

            var tensor = outputs[0];
            if (!TryGetSpatialSize(tensor, out int height, out int width))
                throw new InvalidOperationException("TEED 输出尺寸异常");

            int targetH = lbParams.NewShape.Height > 0 ? lbParams.NewShape.Height : height;
            int targetW = lbParams.NewShape.Width > 0 ? lbParams.NewShape.Width : width;
            float[] probability = CopySigmoidPlane(tensor, batchIndex, height, width);
            if (height != targetH || width != targetW)
            {
                probability = ResizePlane(probability, width, height, targetW, targetH);
                width = targetW;
                height = targetH;
            }

            // 单图推理只保留一张；批量预热不会读这个字段。
            if (batchIndex == 0)
            {
                _lastProbability = probability;
                _lastWidth = width;
                _lastHeight = height;
            }

            return new List<Detection>();
        }

        /// <summary>
        /// 边缘概率 → DeepLSD 口径的距离场，线方向取概率梯度的法向（0–π）。
        /// </summary>
        private static DeepLsdFieldMap BuildFieldMap(float[] probability, int width, int height)
        {
            int count = width * height;
            var distance = new float[count];
            var lineLevel = new float[count];

            using (var prob = Mat.FromPixelData(height, width, MatType.CV_32FC1, probability))
            using (var gx = new Mat())
            using (var gy = new Mat())
            {
                Cv2.Sobel(prob, gx, MatType.CV_32F, 1, 0, 3);
                Cv2.Sobel(prob, gy, MatType.CV_32F, 0, 1, 3);
                var gxArr = new float[count];
                var gyArr = new float[count];
                CopyContinuous(gx, gxArr);
                CopyContinuous(gy, gyArr);

                for (int i = 0; i < count; i++)
                {
                    float p = probability[i];
                    if (p < 0f) p = 0f;
                    else if (p > 1f) p = 1f;
                    distance[i] = (1f - p) * 5f;

                    double line = Math.Atan2(gyArr[i], gxArr[i]) + Math.PI / 2.0;
                    line %= Math.PI;
                    if (line < 0)
                        line += Math.PI;
                    lineLevel[i] = (float)line;
                }
            }

            return new DeepLsdFieldMap
            {
                Width = width,
                Height = height,
                DistanceField = distance,
                LineLevel = lineLevel
            };
        }

        private Mat ToBgr(Mat src, int index)
        {
            if (src.Channels() == 3 && src.Depth() == MatType.CV_8U)
                return src;

            var buf = GetOrCreateBuf(_bgrBufs, index, src.Height, src.Width, MatType.CV_8UC3);
            if (src.Channels() == 1)
                Cv2.CvtColor(src, buf, ColorConversionCodes.GRAY2BGR);
            else if (src.Channels() == 4)
                Cv2.CvtColor(src, buf, ColorConversionCodes.BGRA2BGR);
            else if (src.Depth() != MatType.CV_8U)
                src.ConvertTo(buf, MatType.CV_8UC3);
            else
                src.CopyTo(buf);
            return buf;
        }

        private DenseTensor<float> GetOrCreateInput(int batch, int height, int width)
        {
            if (_inputTensor != null
                && _inputTensor.Dimensions.Length == 4
                && _inputTensor.Dimensions[0] == batch
                && _inputTensor.Dimensions[1] == 3
                && _inputTensor.Dimensions[2] == height
                && _inputTensor.Dimensions[3] == width)
                return _inputTensor;

            _inputTensor = new DenseTensor<float>(new[] { batch, 3, height, width });
            return _inputTensor;
        }

        private void FillBgrMean(Mat bgr, DenseTensor<float> tensor, int batchIndex)
        {
            int height = bgr.Height;
            int width = bgr.Width;
            int plane = height * width;

            unsafe
            {
                fixed (float* p = tensor.Buffer.Span)
                {
                    float* batchBase = p + batchIndex * 3 * plane;
                    using var bPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase), 0);
                    using var gPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase + plane), 0);
                    using var rPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase + 2 * plane), 0);
                    EnsureChannelBuf(0, height, width);
                    EnsureChannelBuf(1, height, width);
                    EnsureChannelBuf(2, height, width);
                    Cv2.ExtractChannel(bgr, _channelBufs[0], 0);
                    Cv2.ExtractChannel(bgr, _channelBufs[1], 1);
                    Cv2.ExtractChannel(bgr, _channelBufs[2], 2);
                    _channelBufs[0].ConvertTo(bPlane, MatType.CV_32FC1, 1.0, -MeanB);
                    _channelBufs[1].ConvertTo(gPlane, MatType.CV_32FC1, 1.0, -MeanG);
                    _channelBufs[2].ConvertTo(rPlane, MatType.CV_32FC1, 1.0, -MeanR);
                }
            }
        }

        private void EnsureChannelBuf(int index, int height, int width)
        {
            var buf = _channelBufs[index];
            if (buf != null && buf.Height == height && buf.Width == width && buf.Type() == MatType.CV_8UC1)
                return;

            buf?.Dispose();
            _channelBufs[index] = new Mat(height, width, MatType.CV_8UC1);
        }

        private static bool TryGetSpatialSize(DenseTensor<float> tensor, out int height, out int width)
        {
            var dims = tensor.Dimensions;
            if (dims.Length >= 2)
            {
                height = dims[dims.Length - 2];
                width = dims[dims.Length - 1];
                return height > 0 && width > 0;
            }

            height = 0;
            width = 0;
            return false;
        }

        private static float[] CopySigmoidPlane(DenseTensor<float> tensor, int batchIndex, int height, int width)
        {
            var span = tensor.Buffer.Span;
            long plane = (long)height * width;
            int trailing = 1;
            var dims = tensor.Dimensions;
            for (int d = 1; d < dims.Length - 2; d++)
            {
                if (dims[d] > 0)
                    trailing *= dims[d];
            }

            long offset = ((long)batchIndex * trailing) * plane;
            if (plane <= 0 || offset < 0 || offset + plane > span.Length)
                throw new InvalidOperationException("TEED 输出尺寸异常");

            var probability = new float[plane];
            for (int i = 0; i < plane; i++)
            {
                float logit = span[(int)offset + i];
                if (logit > 40f) probability[i] = 1f;
                else if (logit < -40f) probability[i] = 0f;
                else probability[i] = 1f / (1f + (float)Math.Exp(-logit));
            }

            return probability;
        }

        private static float[] ResizePlane(float[] source, int width, int height, int targetWidth, int targetHeight)
        {
            using (var src = Mat.FromPixelData(height, width, MatType.CV_32FC1, source))
            using (var dst = new Mat())
            {
                Cv2.Resize(src, dst, new Size(targetWidth, targetHeight), 0, 0, InterpolationFlags.Linear);
                var resized = new float[targetWidth * targetHeight];
                CopyContinuous(dst, resized);
                return resized;
            }
        }

        private static float[] ToFloatArray(Mat gray)
        {
            using (var gray32 = new Mat())
            {
                if (gray.Depth() == MatType.CV_32F)
                    gray.CopyTo(gray32);
                else
                    gray.ConvertTo(gray32, MatType.CV_32FC1);

                var buffer = new float[gray32.Rows * gray32.Cols];
                CopyContinuous(gray32, buffer);
                return buffer;
            }
        }

        private static void CopyContinuous(Mat source, float[] destination)
        {
            int width = source.Width;
            int height = source.Height;
            long step = source.Step();
            for (int y = 0; y < height; y++)
            {
                IntPtr row = new IntPtr(source.Data.ToInt64() + y * step);
                Marshal.Copy(row, destination, y * width, width);
            }
        }

        private static Mat ConvertToGray8(Mat src)
        {
            var result = new Mat();
            if (src.Channels() == 3)
                Cv2.CvtColor(src, result, ColorConversionCodes.BGR2GRAY);
            else if (src.Channels() == 4)
                Cv2.CvtColor(src, result, ColorConversionCodes.BGRA2GRAY);
            else if (src.Depth() != MatType.CV_8U)
                src.ConvertTo(result, MatType.CV_8UC1);
            else
                src.CopyTo(result);
            return result;
        }

        private void ClearLastEdge()
        {
            _lastProbability = null;
            _lastWidth = 0;
            _lastHeight = 0;
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(TeedInferencer));
        }

        public override void Dispose()
        {
            lock (_sync)
            {
                if (_disposed)
                    return;
                _disposed = true;
                ClearLastEdge();
                for (int i = 0; i < _bgrBufs.Count; i++)
                {
                    _bgrBufs[i]?.Dispose();
                    _bgrBufs[i] = null;
                }
                for (int i = 0; i < _channelBufs.Length; i++)
                {
                    _channelBufs[i]?.Dispose();
                    _channelBufs[i] = null;
                }
                base.Dispose();
            }
        }
    }
}
