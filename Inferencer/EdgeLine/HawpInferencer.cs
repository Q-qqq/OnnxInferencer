using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// HAWPv3 动态线框推理器：输入单通道灰度图，输出线段端点与分数。
    /// 模型约束 H/W 为 64 的倍数且 ≥128；后处理已焊进 ONNX，本类负责尺寸对齐、
    /// 坐标映回裁图，并复用 <see cref="LineFilter"/> 做几何筛选。
    /// 图内分数低于阈值时距离矩阵首维为 0；模型在 ReduceMin/ArgMin 前补了一行极大距离，
    /// 避免 CUDA/CPU 对空维归约直接失败。预热图带高对比边缘，以便编译非空候选那条路径。
    /// </summary>
    public sealed class HawpInferencer : AIOnnxInferenceBase, IDisposable
    {
        private const int Alignment = 64;
        private const int MinSize = 128;

        private readonly object _sync = new object();

        private int _maxInputWidth;
        private int _maxInputHeight;

        private string _loadedPath;
        private Driver _loadedProvider;
        private bool _cudaUnavailable;

        private int _linesOutputIndex;
        private int _scoresOutputIndex = 1;

        // PostProcess 写入，DetectLines 在 RunOnnx 返回后读取（持锁）。
        private float[] _lastLinesFlat;
        private float[] _lastScores;
        private int _lastLineCount;
        private int _lastModelWidth;
        private int _lastModelHeight;

        private bool _disposed;

        protected override string LogPrefix => "HAWP ONNX";

        /// <summary>线框推理不需要预处理快照。</summary>
        protected override bool CapturePreprocessedSnapshot => false;

        /// <summary>
        /// 全零图的分数过不了模型内阈值，候选数为 0。
        /// 画高对比直线和色块，让预热走出非空候选，编译实际推理会用到的 kernel。
        /// </summary>
        protected override Mat CreateWarmUpMat(int height, int width)
        {
            var mat = new Mat(height, width, MatType.CV_8UC3, Scalar.All(0));
            int thickness = Math.Max(2, Math.Min(height, width) / 32);
            int y = Math.Min(height - 1, Math.Max(thickness, height / 5));
            int x = Math.Min(width - 1, Math.Max(thickness, width / 4));
            Cv2.Line(mat, new Point(0, y), new Point(width - 1, y), Scalar.All(255), thickness);
            Cv2.Line(mat, new Point(x, 0), new Point(x, height - 1), Scalar.All(255), thickness);

            int rw = Math.Max(4, width / 5);
            int rh = Math.Max(4, height / 5);
            int rx = Math.Max(0, Math.Min(width - rw, width / 2));
            int ry = Math.Max(0, Math.Min(height - rh, height / 2));
            Cv2.Rectangle(mat, new Rect(rx, ry, rw, rh), Scalar.All(255), -1);
            return mat;
        }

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
                throw new FileNotFoundException("HAWP 模型不存在: " + modelPath);
            if (inputWidth <= 0 || inputHeight <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputWidth), "模型输入尺寸必须大于 0");

            lock (_sync)
            {
                ThrowIfDisposed();

                int maxW = AlignDown(inputWidth);
                int maxH = AlignDown(inputHeight);
                if (maxW < MinSize) maxW = MinSize;
                if (maxH < MinSize) maxH = MinSize;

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
                ClearLastOutputs();

                Driver actual = base.Initialize(modelPath, effective, out deviceInfo,
                    warmW, warmH, warmUpBatch: 1);
                _loadedProvider = actual;
                if (effective == Driver.CUDA && actual != Driver.CUDA)
                    _cudaUnavailable = true;

                DeviceInfo = string.IsNullOrEmpty(deviceInfo)
                    ? (actual == Driver.CUDA ? "CUDA GPU (device 0)" : "CPU")
                    : deviceInfo;

                // Initialize 预热已跑过 PostProcess；这里按名称校正下标，供后续正式推理使用。
                ResolveOutputIndices();
            }
        }

        /// <summary>
        /// 按裁图边长和界面上限决定模型输入：对齐 64，下限 128，超过上限截断。
        /// </summary>
        public static int ResolveInputSize(int size, int maxSize)
        {
            int cappedMax = AlignDown(maxSize);
            if (cappedMax < MinSize)
                cappedMax = MinSize;

            if (size >= cappedMax)
                return cappedMax;

            if (size <= MinSize)
                return MinSize;

            return AlignUp(size);
        }

        private static int AlignDown(int size)
        {
            if (size < Alignment)
                return 0;
            return (size / Alignment) * Alignment;
        }

        private static int AlignUp(int size)
        {
            if (size <= MinSize)
                return MinSize;
            return ((size + Alignment - 1) / Alignment) * Alignment;
        }

        private void ResolveOutputIndices()
        {
            var outputInfo = GetOutputInfo();
            if (outputInfo == null || outputInfo.Count < 2)
                throw new InvalidOperationException("HAWP 模型应有两个输出节点（lines、scores）");

            var names = new List<string>(outputInfo.Count);
            foreach (var info in outputInfo)
                names.Add(info?.Name ?? string.Empty);

            int linesIndex = names.FindIndex(n =>
                n.IndexOf("line", StringComparison.OrdinalIgnoreCase) >= 0);
            int scoresIndex = names.FindIndex(n =>
                n.IndexOf("score", StringComparison.OrdinalIgnoreCase) >= 0);

            if (linesIndex < 0)
                linesIndex = 0;
            if (scoresIndex < 0 || scoresIndex == linesIndex)
                scoresIndex = linesIndex == 0 ? 1 : 0;

            _linesOutputIndex = linesIndex;
            _scoresOutputIndex = scoresIndex;
            OnnxLog.Info("HAWP 输出映射: lines=" + names[_linesOutputIndex] + "[" + _linesOutputIndex
                + "], scores=" + names[_scoresOutputIndex] + "[" + _scoresOutputIndex + "]");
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
        /// 推理并完成坐标映回与 <see cref="LineFilter"/> 后处理。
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
                    throw new InvalidOperationException("HAWP 模型尚未加载，请先调用 LoadModel()");

                cancellationToken.ThrowIfCancellationRequested();

                Mat gray8 = null;
                try
                {
                    gray8 = (gray.Channels() == 1 && gray.Depth() == MatType.CV_8U)
                        ? gray
                        : ConvertToGray8(gray);

                    ClearLastOutputs();
                    var inferWatch = Stopwatch.StartNew();
                    RunOnnx(new List<Mat> { gray8 }, cancellationToken);
                    double inferMs = inferWatch.Elapsed.TotalMilliseconds;

                    if (_lastLinesFlat == null || _lastScores == null || _lastLineCount < 0)
                    {
                        return new DeepLsdLineResult
                        {
                            Error = "HAWP 输出张量解析失败",
                            FieldMs = inferMs
                        };
                    }

                    double scaleX = _lastModelWidth > 0 ? (double)gray8.Width / _lastModelWidth : 1.0;
                    double scaleY = _lastModelHeight > 0 ? (double)gray8.Height / _lastModelHeight : 1.0;
                    double scoreThreshold = Math.Max(0.0, options.ScoreThreshold);

                    var raw = new List<LsdLineNative>(_lastLineCount);
                    for (int i = 0; i < _lastLineCount; i++)
                    {
                        double score = _lastScores[i];
                        if (!(score >= scoreThreshold))
                            continue;

                        int baseIndex = i * 4;
                        double x1 = _lastLinesFlat[baseIndex] * scaleX;
                        double y1 = _lastLinesFlat[baseIndex + 1] * scaleY;
                        double x2 = _lastLinesFlat[baseIndex + 2] * scaleX;
                        double y2 = _lastLinesFlat[baseIndex + 3] * scaleY;
                        if (!IsFinite(x1) || !IsFinite(y1) || !IsFinite(x2) || !IsFinite(y2))
                            continue;
                        if (!IsFinite(score))
                            continue;

                        // Precision / NegLogNfa 都存 HAWP 分数，结果表读 NegLogNfa，合并时取 Max 保留最高分。
                        raw.Add(new LsdLineNative
                        {
                            X1 = x1,
                            Y1 = y1,
                            X2 = x2,
                            Y2 = y2,
                            Width = 1.0,
                            P = score,
                            NegLogNfa = score
                        });
                    }

                    var filterWatch = Stopwatch.StartNew();
                    ComputeImageGradient(gray8, out float[] gradientX, out float[] gradientY);
                    var lines = LineFilter.Process(
                        raw.ToArray(),
                        null,
                        null,
                        gradientX,
                        gradientY,
                        gray8.Width,
                        gray8.Height,
                        options,
                        out int matchedCount);

                    // 合并后若 NegLogNfa 异常丢失，用 Precision（同分来源）兜底。
                    if (lines != null)
                    {
                        foreach (DeepLsdLine line in lines)
                        {
                            if (line == null)
                                continue;
                            if (line.NegLogNfa <= 0 && line.Precision > 0)
                                line.NegLogNfa = line.Precision;
                            else if (line.Precision <= 0 && line.NegLogNfa > 0)
                                line.Precision = line.NegLogNfa;
                        }
                    }

                    double filterMs = filterWatch.Elapsed.TotalMilliseconds;

                    // FieldMs 记推理；LsdMs 记筛选（HAWP 无原生 LSD）。
                    return new DeepLsdLineResult
                    {
                        Lines = lines,
                        FieldMap = null,
                        CandidateCount = raw.Count,
                        FilteredCount = matchedCount,
                        FieldMs = inferMs,
                        LsdMs = filterMs
                    };
                }
                finally
                {
                    if (!ReferenceEquals(gray8, gray))
                        gray8?.Dispose();
                }
            }
        }

        /// <summary>
        /// 解析 lines / scores。不产生 Detection，结果写入内部字段供 DetectLines 读取。
        /// </summary>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            if (outputs == null || outputs.Count < 2)
                throw new InvalidOperationException("HAWP 输出张量解析失败");

            // 优先按名称下标；若 OutputMetadata 枚举顺序与 Run 不一致，再按形状兜底，
            // 避免把 lines 当成 scores（或反过来）导致分数全是 0 / 坐标错乱。
            if (!TryResolveOutputTensors(outputs, out var linesTensor, out var scoresTensor))
                throw new InvalidOperationException("HAWP 输出张量解析失败");

            int lineCount = ResolveLeadingCount(linesTensor);
            int scoreCount = ResolveLeadingCount(scoresTensor);
            int count = Math.Min(lineCount, scoreCount);

            // 空结果合法（图内无过阈线段）。
            if (count == 0)
            {
                _lastLinesFlat = Array.Empty<float>();
                _lastScores = Array.Empty<float>();
                _lastLineCount = 0;
            }
            else
            {
                if (!IsLinesShape(linesTensor))
                    throw new InvalidOperationException("HAWP lines 输出应为 [N,4]");

                var lineSpan = linesTensor.Buffer.Span;
                long needLines = (long)count * 4;
                if (needLines > lineSpan.Length)
                    throw new InvalidOperationException("HAWP 输出长度不足");

                _lastLinesFlat = lineSpan.Slice(0, (int)needLines).ToArray();
                _lastScores = CopyScores(scoresTensor, count);
                _lastLineCount = count;
            }

            // NewShape = (Height, Width)；无 LetterBox 时与输入张量尺寸一致。
            _lastModelHeight = lbParams.NewShape.Height;
            _lastModelWidth = lbParams.NewShape.Width;

            return new List<Detection>();
        }

        private void ClearLastOutputs()
        {
            _lastLinesFlat = null;
            _lastScores = null;
            _lastLineCount = -1;
            _lastModelWidth = 0;
            _lastModelHeight = 0;
        }

        private bool TryResolveOutputTensors(
            IReadOnlyList<DenseTensor<float>> outputs,
            out DenseTensor<float> linesTensor,
            out DenseTensor<float> scoresTensor)
        {
            linesTensor = null;
            scoresTensor = null;

            int linesIndex = _linesOutputIndex;
            int scoresIndex = _scoresOutputIndex;
            if (linesIndex >= 0 && linesIndex < outputs.Count
                && scoresIndex >= 0 && scoresIndex < outputs.Count
                && linesIndex != scoresIndex
                && outputs[linesIndex] != null
                && outputs[scoresIndex] != null
                && IsLinesShape(outputs[linesIndex])
                && IsScoresShape(outputs[scoresIndex]))
            {
                linesTensor = outputs[linesIndex];
                scoresTensor = outputs[scoresIndex];
                return true;
            }

            foreach (var tensor in outputs)
            {
                if (tensor == null)
                    continue;
                if (linesTensor == null && IsLinesShape(tensor))
                    linesTensor = tensor;
                else if (scoresTensor == null && IsScoresShape(tensor))
                    scoresTensor = tensor;
            }

            return linesTensor != null && scoresTensor != null;
        }

        private static bool IsLinesShape(DenseTensor<float> tensor)
        {
            var dims = tensor.Dimensions;
            return dims.Length >= 2 && dims[0] >= 0 && dims[dims.Length - 1] == 4;
        }

        private static bool IsScoresShape(DenseTensor<float> tensor)
        {
            var dims = tensor.Dimensions;
            if (dims.Length == 1)
                return dims[0] >= 0;
            // 少数导出为 [N,1]
            return dims.Length == 2 && dims[0] >= 0 && dims[1] == 1;
        }

        private static int ResolveLeadingCount(DenseTensor<float> tensor)
        {
            var dims = tensor.Dimensions;
            if (dims.Length < 1 || dims[0] < 0)
                return 0;
            return dims[0];
        }

        private static float[] CopyScores(DenseTensor<float> scoresTensor, int count)
        {
            if (count <= 0)
                return Array.Empty<float>();

            var scoreSpan = scoresTensor.Buffer.Span;
            if (count > scoreSpan.Length)
                throw new InvalidOperationException("HAWP scores 输出长度不足");

            // [N] / [N,1] 均为前 N 个连续元素。
            return scoreSpan.Slice(0, count).ToArray();
        }

        private static bool IsFinite(double value)
        {
            return !double.IsNaN(value) && !double.IsInfinity(value);
        }

        /// <summary>
        /// 与 FieldMapBuilder 同口径的图像梯度，供 LineFilter 灰度阈值使用。
        /// </summary>
        private static void ComputeImageGradient(Mat gray, out float[] gradientX, out float[] gradientY)
        {
            using (var grayF = new Mat())
            using (var blurred = new Mat())
            {
                if (gray.Depth() == MatType.CV_32F)
                    gray.CopyTo(grayF);
                else
                    gray.ConvertTo(grayF, MatType.CV_32FC1);

                Cv2.GaussianBlur(grayF, blurred, new Size(7, 7), 1.0);

                int width = gray.Width;
                int height = gray.Height;
                int count = width * height;
                var pixels = new float[count];
                CopyContinuous(blurred, pixels);

                gradientX = new float[count];
                gradientY = new float[count];
                for (int y = 0; y < height; y++)
                {
                    int row = y * width;
                    for (int x = 1; x < width; x++)
                        gradientX[row + x] = pixels[row + x] - pixels[row + x - 1];
                }
                for (int y = 1; y < height; y++)
                {
                    int row = y * width;
                    int previousRow = row - width;
                    for (int x = 0; x < width; x++)
                        gradientY[row + x] = pixels[row + x] - pixels[previousRow + x];
                }
            }
        }

        private static void CopyContinuous(Mat source, float[] destination)
        {
            int width = source.Width;
            int height = source.Height;
            for (int y = 0; y < height; y++)
            {
                IntPtr rowPtr = new IntPtr(source.Data.ToInt64() + y * source.Step());
                Marshal.Copy(rowPtr, destination, y * width, width);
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

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(HawpInferencer));
        }

        public override void Dispose()
        {
            lock (_sync)
            {
                if (_disposed)
                    return;
                _disposed = true;
                ClearLastOutputs();
                base.Dispose();
            }
        }
    }
}
