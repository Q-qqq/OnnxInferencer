using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// DeepLSD 专用推理器：输入单通道灰度图，输出 df 与 line_level 两个线场。
    /// 继承 <see cref="AIOnnxInferenceBase"/> 复用会话初始化/设备回退/元数据解析/
    /// 加载时预热/预处理张量填充与 RunOnnx 管线；线场结果通过 PostProcess 写入内部字段，
    /// 不产生 Detection 结果。
    /// </summary>
    public sealed class DeepLsdFieldInferencer : AIOnnxInferenceBase, IDisposable
    {
        private readonly object _sync = new object();

        // LoadModel 传入的输入尺寸上限；决定 ResolveCommonInputSize/FitToInput 的目标尺寸，
        // 也是调用方保存尺寸预热时的截断上限。
        private int _maxInputWidth;
        private int _maxInputHeight;

        // 会话缓存键：基类 Initialize 只按模型路径复用，设备/上限变化由本类判断。
        private string _loadedPath;
        private Driver _loadedProvider;     // 实际生效设备（CUDA 回退后为 CPU）
        private bool _cudaUnavailable;      // 路径/上限变化时才重新尝试 CUDA

        // 由 GetOutputInfo() 的名称解析出的输出下标。
        private int _dfOutputIndex;
        private int _lineLevelOutputIndex = 1;

        // PostProcess 把线场写到这里，Infer 在 RunOnnx 返回后读取（整个过程持锁）。
        private DeepLsdFieldMap _lastFieldMap;
        private bool _disposed;

        protected override string LogPrefix => "DeepLSD ONNX";

        /// <summary>线场推理不需要预处理快照，跳过 RunOnnx 每帧的 Clone。</summary>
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
        /// 加载模型；模型路径、输入尺寸上限与执行设备未变化时复用现有会话，
        /// 但复用分支会按本次传入的预热尺寸在基类内部补热。
        /// 复用基类的 CUDA→CPU 回退与加载时预热。
        /// </summary>
        /// <param name="warmUpWidth">预热输入宽度；&lt;=0 时按模型默认尺寸兜底</param>
        /// <param name="warmUpHeight">预热输入高度；&lt;=0 时按模型默认尺寸兜底</param>
        public void LoadModel(string modelPath, Driver provider, int inputWidth, int inputHeight,
            int warmUpWidth, int warmUpHeight, out string deviceInfo)
        {
            if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
                throw new FileNotFoundException("DeepLSD 模型不存在: " + modelPath);
            if (inputWidth <= 0 || inputHeight <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputWidth), "模型输入尺寸必须大于 0");

            lock (_sync)
            {
                ThrowIfDisposed();

                bool configChanged = !string.Equals(_loadedPath, modelPath, StringComparison.OrdinalIgnoreCase)
                                     || _maxInputWidth != inputWidth
                                     || _maxInputHeight != inputHeight;
                if (configChanged)
                    _cudaUnavailable = false;

                // 必须在 base.Initialize 之前赋值：PreProcess 的 ResolveCommonInputSize /
                // FitToInput 重写会读取上限（预热也在 base.Initialize 内执行）
                _maxInputWidth = inputWidth;
                _maxInputHeight = inputHeight;

                Driver effective = provider == Driver.CUDA && _cudaUnavailable ? Driver.CPU : provider;
                if (HasSession && !configChanged && _loadedProvider == effective)
                {
                    deviceInfo = DeviceInfo;
                    // 会话复用：预热尺寸/batch 变化时由基类复用分支补热，不重建会话
                    base.Initialize(modelPath, effective, out _, warmUpWidth, warmUpHeight, 1);
                    return;
                }

                // 基类只在模型路径未变时复用会话，设备/上限变化必须先释放。
                ResetSession();
                _loadedPath = modelPath;
                _lastFieldMap = null;

                Driver actual = base.Initialize(modelPath, effective, out deviceInfo,
                    warmUpWidth, warmUpHeight, warmUpBatch: 1);
                _loadedProvider = actual;               // 存实际设备，避免 CUDA 回退后每次重建
                if (effective == Driver.CUDA && actual != Driver.CUDA)
                    _cudaUnavailable = true;

                DeviceInfo = string.IsNullOrEmpty(deviceInfo)
                    ? (actual == Driver.CUDA ? "CUDA GPU (device 0)" : "CPU")
                    : deviceInfo;

                ResolveOutputIndices();
            }
        }

        /// <summary>
        /// 从模型元数据解析 df / line_level 的输出下标。
        /// ORT Run 的返回顺序与 OutputMetadata 顺序一致，保留 0/1 兜底。
        /// </summary>
        private void ResolveOutputIndices()
        {
            var outputInfo = GetOutputInfo();
            if (outputInfo == null || outputInfo.Count < 2)
                throw new InvalidOperationException("DeepLSD 模型应有两个输出节点（df、line_level）");

            var names = new List<string>(outputInfo.Count);
            foreach (var info in outputInfo)
                names.Add(info?.Name ?? string.Empty);

            int dfIndex = names.FindIndex(n =>
                n.IndexOf("df", StringComparison.OrdinalIgnoreCase) >= 0 ||
                n.IndexOf("distance", StringComparison.OrdinalIgnoreCase) >= 0);
            int lineIndex = names.FindIndex(n =>
                n.IndexOf("line", StringComparison.OrdinalIgnoreCase) >= 0 ||
                n.IndexOf("angle", StringComparison.OrdinalIgnoreCase) >= 0);

            if (dfIndex < 0)
                dfIndex = 0;
            if (lineIndex < 0 || lineIndex == dfIndex)
                lineIndex = dfIndex == 0 ? 1 : 0;

            _dfOutputIndex = dfIndex;
            _lineLevelOutputIndex = lineIndex;
            OnnxLog.Info("DeepLSD 输出映射: df=" + names[_dfOutputIndex] + "[" + _dfOutputIndex + "], line_level="
                + names[_lineLevelOutputIndex] + "[" + _lineLevelOutputIndex + "]");
        }

        /// <summary>
        /// 动态输入：每边按 <see cref="ResolveInputSize"/> 对齐 32 并以 LoadModel 的上限截断，
        /// 与旧 Infer 的 tensor 尺寸口径一致；静态模型直接用模型输入尺寸。
        /// </summary>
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

            // 上限未设置时的防御回退（正常流程 LoadModel 必定先赋值）。
            base.ResolveCommonInputSize(inputMats, out commonW, out commonH);
        }

        /// <summary>
        /// DeepLSD 直接拉伸到目标尺寸：不加 LetterBox 灰边、允许纵横比变化，
        /// 与旧 Infer 中 Cv2.Resize(gray8, target) 的口径一致。
        /// </summary>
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
        /// 按裁图边长和界面设定的上限决定模型输入。超过上限的边缩到上限，其余向上取能盖住原边长的最小 32 倍数。
        /// </summary>
        public static int ResolveInputSize(int size, int maxSize)
        {
            const int alignment = 32;
            if (maxSize < alignment)
                maxSize = alignment;
            else if (maxSize % alignment != 0)
                maxSize = (maxSize / alignment) * alignment;

            if (size >= maxSize)
                return maxSize;
            if (size <= alignment)
                return alignment;
            return ((size + alignment - 1) / alignment) * alignment;
        }

        /// <summary>
        /// 对单幅灰度图执行推理。宽高分别按 <see cref="ResolveInputSize"/> 缩放后送入模型。
        /// 复用基类 RunOnnx 管线：预处理、通道转换、张量复用、推理计时与 GC 低延迟。
        /// </summary>
        public DeepLsdFieldMap Infer(Mat gray, CancellationToken cancellationToken)
        {
            if (gray == null || gray.Empty())
                throw new ArgumentException("输入图像为空", nameof(gray));

            lock (_sync)
            {
                ThrowIfDisposed();
                if (!HasSession)
                    throw new InvalidOperationException("DeepLSD 模型尚未加载，请先调用 LoadModel()");

                cancellationToken.ThrowIfCancellationRequested();

                Mat gray8 = null;
                try
                {
                    // 保持旧行为：先灰度化/8U 化，再进入 resize。
                    gray8 = (gray.Channels() == 1 && gray.Depth() == MatType.CV_8U)
                        ? gray
                        : ConvertToGray8(gray);

                    _lastFieldMap = null;
                    RunOnnx(new List<Mat> { gray8 }, cancellationToken); // 线场模型无 Detection，结果走 _lastFieldMap

                    var map = _lastFieldMap;
                    if (map == null)
                        throw new InvalidOperationException("DeepLSD 输出张量解析失败");
                    return map;
                }
                finally
                {
                    if (!ReferenceEquals(gray8, gray))
                        gray8?.Dispose();
                }
            }
        }

        /// <summary>
        /// 解析 df / line_level 两个线场。线场模型不产生 Detection，结果写入 <see cref="_lastFieldMap"/>
        /// 由 <see cref="Infer"/> 读取；返回空列表仅为满足基类管线契约。
        /// </summary>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            if (outputs == null || outputs.Count < 2)
                throw new InvalidOperationException("DeepLSD 输出张量解析失败");

            int dfIndex = _dfOutputIndex;
            int lineIndex = _lineLevelOutputIndex;
            if (dfIndex < 0 || dfIndex >= outputs.Count ||
                lineIndex < 0 || lineIndex >= outputs.Count || dfIndex == lineIndex)
            {
                dfIndex = 0;
                lineIndex = 1;
            }

            var dfTensor = outputs[dfIndex];
            var lineTensor = outputs[lineIndex];
            if (dfTensor == null || lineTensor == null)
                throw new InvalidOperationException("DeepLSD 输出张量解析失败");

            if (!TryGetSpatialSize(dfTensor, out int height, out int width) ||
                !TryGetSpatialSize(lineTensor, out int lineHeight, out int lineWidth) ||
                height != lineHeight || width != lineWidth)
                throw new InvalidOperationException("DeepLSD 输出尺寸异常: df/line_level 空间尺寸不一致");

            _lastFieldMap = new DeepLsdFieldMap
            {
                Width = width,
                Height = height,
                DistanceField = CopyPlane(dfTensor, batchIndex, height, width, "df"),
                LineLevel = CopyPlane(lineTensor, batchIndex, height, width, "line_level")
            };

            return new List<Detection>();
        }

        /// <summary>取输出张量最后两维作为场图高宽（模型输出为 [B,H,W]）。</summary>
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

        /// <summary>按 batch 槽位拷贝单张场图；长度不足时抛出（避免 FieldMapBuilder 越界读取）。</summary>
        private static float[] CopyPlane(DenseTensor<float> tensor, int batchIndex, int height, int width, string name)
        {
            var span = tensor.Buffer.Span;
            long planeSize = (long)height * width;
            long offset = (long)batchIndex * planeSize;
            if (planeSize <= 0 || offset < 0 || offset + planeSize > span.Length)
                throw new InvalidOperationException(
                    string.Format("DeepLSD 输出尺寸异常: {0}={1}, 期望={2}", name, span.Length, offset + planeSize));

            return span.Slice((int)offset, (int)planeSize).ToArray();
        }

        /// <summary>
        /// 推理并完成 LSD 提线与后处理。调用前需先 <see cref="LoadModel"/>。
        /// </summary>
        public DeepLsdLineResult DetectLines(Mat gray, DeepLsdLineOptions options, CancellationToken cancellationToken)
        {
            if (options == null)
                options = new DeepLsdLineOptions();

            var fieldMap = Infer(gray, cancellationToken);
            var fieldWatch = System.Diagnostics.Stopwatch.StartNew();
            FieldMapBuilder.Build(
                gray,
                fieldMap,
                options,
                out var gradientNorm,
                out var gradientAngle,
                out var resizedDistanceField,
                out var resizedLineLevel,
                out var gradientX,
                out var gradientY);
            double fieldMs = fieldWatch.Elapsed.TotalMilliseconds;

            // 候选数必须与 MaxLineCount 解耦：原生 LSD 按扫描顺序返回并截取前 maxLineCnt 条，
            // 若候选数随最大线数变化，改“最大线数”会换掉参与排序/合并的候选集合，
            // 出现“最大线数 1 的那条不在最大线数 4 的结果里”。
            // 固定下限 500 条，最大线数只决定筛选后输出几条。
            const int MinimumCandidateCount = 500;
            int candidateLimit = Math.Max(MinimumCandidateCount, options.MaxLineCount * 5);
            var lsdWatch = System.Diagnostics.Stopwatch.StartNew();
            string lsdError = LsdNative.TryDetect(
                ToFloatArray(gray),
                gradientNorm,
                gradientAngle,
                gray.Width,
                gray.Height,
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
                gray.Width,
                gray.Height,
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

        private static float[] ToFloatArray(Mat gray)
        {
            using (var gray32 = new Mat())
            {
                if (gray.Depth() == MatType.CV_32F)
                    gray.CopyTo(gray32);
                else
                    gray.ConvertTo(gray32, MatType.CV_32FC1);

                var buffer = new float[gray32.Rows * gray32.Cols];
                for (int y = 0; y < gray32.Rows; y++)
                {
                    IntPtr source = new IntPtr(gray32.Data.ToInt64() + y * gray32.Step());
                    Marshal.Copy(source, buffer, y * gray32.Cols, gray32.Cols);
                }
                return buffer;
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
                throw new ObjectDisposedException(nameof(DeepLsdFieldInferencer));
        }

        public override void Dispose()
        {
            lock (_sync)
            {
                if (_disposed)
                    return;
                _disposed = true;
                _lastFieldMap = null;
                base.Dispose();
            }
        }
    }
}