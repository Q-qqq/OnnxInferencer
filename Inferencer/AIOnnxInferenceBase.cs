using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Newtonsoft.Json;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// AI ONNX 推理提供者基类。
    /// 封装 ONNX 会话初始化（CPU/CUDA、GPU 失败自动回退）、模型元数据解析、
    /// 输入 Tensor 复用缓冲和统一的推理管线（PreProcess → session.Run → PostProcess）。
    /// 子类必须实现 <see cref="PostProcess"/> 完成各自模型的输出解析，
    /// 需要特殊输入处理时重写 <see cref="PreProcess"/>。
    /// 输出统一为 <see cref="Detection"/> 列表（元素为各模型自己的具体类型，调用方 as 转换）；
    /// 不产生 Detection 的模型（如 DeepLSD 线场）可在 <see cref="PostProcess"/> 中把结果写入自有字段，
    /// 返回空列表，同时复用整条 RunOnnx 管线。
    /// </summary>
    public abstract class AIOnnxInferenceBase
    {
        private InferenceSession _session;
        private string _loadedModelPath;
        private string _deviceInfo;

        // 预热状态：记录当前会话已预热的形状，会话复用时判断是否需要按新形状补热
        private bool _warmUpDone;
        private int _warmedUpWidth;
        private int _warmedUpHeight;
        private int _warmedUpBatch;

        // ONNX 元数据缓存
        private List<OnnxTensorInfo> _inputInfo;
        private List<OnnxTensorInfo> _outputInfo;

        /// <summary>完整模型元数据（含 Ultralytics 附加 metadata_props，如 names/stride/imgsz）</summary>
        protected OnnxModelMetadata _modelMetadata;

        // 模型布局信息
        protected InputMode _inputMode;
        protected int _modelInputWidth;
        protected int _modelInputHeight;
        protected int _modelInputChannels;
        protected string _inputNodeName;

        // 复用 DenseTensor 缓冲区，避免每帧 5MB 分配导致 GC 堆碎片化（CUDA DMA pin 加剧）
        private DenseTensor<float> _cachedTensor;

        // fp16 输入模型的 Float16 缓冲区（ultralytics half=True 导出的模型输入节点为 float16）
        private DenseTensor<Float16> _cachedTensor16;

        /// <summary>模型输入是否为 float16（fp16 导出模型的输入节点类型为 Float16，推理时必须喂 Half 张量）</summary>
        private bool _fp16Input;

        // 填充管线复用的中间缓冲：NHWC 路径 BGR→RGB 的 8U 临时图
        // （NCHW 路径改为 Split 8U + 逐通道直写张量平面，不再使用交错 float 缓冲）
        private Mat _fillTemp;

        // NCHW 填充按通道抽取（ExtractChannel）用的 3 个单通道 8U 复用缓冲（顺序 = 源图 B/G/R 通道），
        // cv::extractChannel 对尺寸匹配的已有 Mat 原地复用缓冲，无每帧分配
        private readonly Mat[] _splitChannelBufs = new Mat[3];

        // 几何适配复用缓冲（按 batch 槽位复用，避免每帧大块内存分配引起 GC 抖动与首次触页开销）：
        // 缩放中间结果 / 最终结果 / 通道转换结果；输入图本身不再被原地修改。
        // 检测走左上对齐 LetterBox；分类按预处理类型走中心裁剪或居中 LetterBox，共用同一组缓冲。
        protected readonly List<Mat> _lbResizeBufs = new();
        protected readonly List<Mat> _lbFinalBufs = new();
        private readonly List<Mat> _lbConvertBufs = new();

        private Driver _provider;

        /// <summary>
        /// 日志前缀，子类重写以区分模型类型（如 "YOLO ONNX"）
        /// </summary>
        protected virtual string LogPrefix => "AI ONNX";

        /// <summary>
        /// 最近一次 RunOnnx 的预处理耗时（毫秒）：由工具在运行结束后读取并记录日志；
        /// batch 固定为 1 的模型逐图回退时，为所有图累加值。
        /// </summary>
        public double PreprocessMs { get; private set; }

        /// <summary>最近一次 RunOnnx 的推理（session.Run）耗时（毫秒，逐图回退时累加）</summary>
        public double InferenceMs { get; private set; }

        /// <summary>最近一次 RunOnnx 的后处理解析耗时（毫秒，逐图回退时累加）</summary>
        public double PostprocessMs { get; private set; }

        /// <summary>最近一次 RunOnnx 的总耗时（毫秒）= 预处理 + 推理 + 解析</summary>
        public double TotalMs => PreprocessMs + InferenceMs + PostprocessMs;

        /// <summary>
        /// 最近一次 RunOnnx 送入模型的张量形状，NCHW：batch x channels x height x width。
        /// 取 LetterBox 与通道转换之后的尺寸。batch 固定为 1 且逐图尺寸不同时，用逗号分隔每次的形状。
        /// </summary>
        public string InputShape { get; private set; }

        /// <summary>
        /// 最近一次真实 RunOnnx 送入模型的输入宽度（LetterBox/裁剪 + 通道转换之后）。
        /// 切片推理时为切片尺寸；预热不会写入。供工具持久化后下次加载模型时按实际形状预热。
        /// </summary>
        public int LastInputWidth { get; private set; }

        /// <summary>最近一次真实 RunOnnx 送入模型的输入高度（切片推理时为切片尺寸）</summary>
        public int LastInputHeight { get; private set; }

        /// <summary>最近一次真实 RunOnnx 的输入 batch（切片推理为切片批量数）</summary>
        public int LastInputBatch { get; private set; }

        /// <summary>
        /// 最近一次 RunOnnx 预处理完成后的图像快照（LetterBox/裁剪 + 通道转换之后、填入张量之前），
        /// 与输入顺序对齐。内部缓冲会被下一帧复用，故此处为 Clone 副本；
        /// 调用方只读，下一轮 <see cref="RunOnnx"/> 会释放并替换。batch=1 逐图回退时按图追加。
        /// </summary>
        public IReadOnlyList<Mat> LastPreprocessedImages => _lastPreprocessedImages;

        private readonly List<Mat> _lastPreprocessedImages = new();

        /// <summary>仅正式 RunOnnx 管线捕获预处理快照；预热不捕获。</summary>
        private bool _capturePreprocessedImages;

        /// <summary>
        /// RunOnnx 管线是否把每张预处理结果 Clone 到 LastPreprocessedImages（工具 Record 需要）。
        /// 不需要快照的推理器重写为 false，省去每帧大块 Clone。
        /// </summary>
        protected virtual bool CapturePreprocessedSnapshot => true;

        /// <summary>
        /// 加载模型并准备推理。模型路径未变更且 session 已存在时直接复用；
        /// 复用时会根据传入的预热尺寸/batch 判断是否需要重新预热。
        /// CUDA 加载失败时自动回退 CPU；CPU 使用默认 CPU EP；CUDA 与 CPU 均加载失败时直接抛出异常。
        /// 预热由本方法内部完成，调用方只需传入实际推理会用到的输入尺寸。
        /// </summary>
        /// <param name="modelPath">ONNX 模型文件路径</param>
        /// <param name="provider">请求的执行设备（CPU/CUDA）</param>
        /// <param name="deviceInfo">输出实际使用的设备信息</param>
        /// <param name="warmUpWidth">预热输入宽度；&lt;=0 时按模型默认尺寸解析</param>
        /// <param name="warmUpHeight">预热输入高度；&lt;=0 时按模型默认尺寸解析</param>
        /// <param name="warmUpBatch">预热 batch；&lt;=0 时按 1</param>
        /// <param name="enableWarmUp">是否预热（元数据预览等场景可关闭）</param>
        /// <returns>实际使用的执行设备（CUDA 回退时返回 CPU）</returns>
        public virtual Driver Initialize(string modelPath, Driver provider, out string deviceInfo,
            int warmUpWidth = 0, int warmUpHeight = 0, int warmUpBatch = 1, bool enableWarmUp = true)
        {
            if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
                throw new FileNotFoundException($"ONNX 模型不存在: {modelPath}");

            // 如果模型路径未变更且 session 已存在，则复用；
            // 复用会话时若传入的预热尺寸/batch 与上次不同，补一次预热（不重建会话）
            if (_session != null && string.Equals(_loadedModelPath, modelPath, StringComparison.OrdinalIgnoreCase))
            {
                deviceInfo = _deviceInfo;
                if (enableWarmUp && NeedsWarmUp(warmUpWidth, warmUpHeight, warmUpBatch))
                    WarmUp(warmUpWidth, warmUpHeight, warmUpBatch);
                return _provider;
            }

            DisposeSession();

            if (provider == Driver.CUDA)
            {
                try
                {
                    return LoadSessionCore(modelPath, Driver.CUDA, out deviceInfo,
                        warmUpWidth, warmUpHeight, warmUpBatch, enableWarmUp);
                }
                catch (Exception ex)
                {
                    OnnxLog.Warn($"{LogPrefix}: CUDA 加载失败，自动回退到 CPU 重试。原因: {ex.Message}");
                }
            }

            // CPU 直接加载，或 CUDA 失败后回退到默认 CPU EP
            try
            {
                return LoadSessionCore(modelPath, Driver.CPU, out deviceInfo,
                    warmUpWidth, warmUpHeight, warmUpBatch, enableWarmUp);
            }
            catch (Exception ex)
            {
                string detail = provider == Driver.CUDA ? "，CUDA 与 CPU 均加载失败" : "";
                OnnxLog.Error($"{LogPrefix} 加载 ONNX 模型失败: {modelPath}{detail}", ex);
                throw;
            }
        }

        /// <summary>
        /// 按指定设备创建 ONNX 会话并解析模型元数据。
        /// 失败时清理半初始化会话并抛出异常，由 <see cref="Initialize"/> 决定回退其他设备或向上抛出。
        /// </summary>
        private Driver LoadSessionCore(string modelPath, Driver driver, out string deviceInfo,
            int warmUpWidth, int warmUpHeight, int warmUpBatch, bool enableWarmUp)
        {
            using var options = new SessionOptions();

            if (driver == Driver.CUDA)
            {
                using (var cudaOpts = new OrtCUDAProviderOptions())
                {
                    cudaOpts.UpdateOptions(new Dictionary<string, string>
                    {
                        { "arena_extend_strategy", "kSameAsRequested" }, // 按请求大小扩展内存池，避免默认翻倍策略造成显存碎片（ORT 1.26.0 不支持 kNoArena，会解析失败回退 CPU）
                        { "cudnn_conv_algo_search", "HEURISTIC" },  // 启发式选卷积算法，避免穷举搜索带来的性能波动
                        // 默认 0：session 的 stream_ 为 nullptr，OnRunEnd 执行 cudaStreamSynchronize(NULL)
                        // （legacy 默认流 = 整卡同步）。3 路并发时每路都等到另外两路结束，40ms×3≈120ms。
                        // 设为 1：本会话创建独立 non-blocking stream，OnRunEnd 只等自己的流。
                        { "use_ep_level_unified_stream", "1" },
                        // 拷贝若走默认流，仍会与其他会话的计算流隐式同步，必须关掉
                        { "do_copy_in_default_stream", "0" },
                    });
                    options.AppendExecutionProvider_CUDA(cudaOpts);
                }
                // ORT 1.26：独立 CUDA stream + 默认 EnableMemoryPattern 会把 memory-pattern 块打上
                // 与回收路径不匹配的 stream 标签，arena 无法复用，显存随推理次数线性上涨。
                // 关 memory pattern 后仍走 CUDA arena，只是不再缓存跨 Run 的分配模式。
                options.EnableMemoryPattern = false;
                // CUDA kernel 不依赖 ORT 线程池；多会话并发时 IntraOp>1 会互相抢 CPU 线程
                options.IntraOpNumThreads = 1;
                options.InterOpNumThreads = 1;
                OnnxLog.Info($"{LogPrefix}: CUDA EP 已启用 (每会话独立 stream，OnRunEnd 非整卡同步)。模型: {Path.GetFileName(modelPath)}");
            }
            else
            {
                options.AppendExecutionProvider_CPU();
            }

            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

            try
            {
                _session = new InferenceSession(modelPath, options);
                _loadedModelPath = modelPath;
                _provider = driver;
                _deviceInfo = driver == Driver.CUDA ? "CUDA GPU (device 0)" : "CPU";

                // 解析模型元数据
                ParseModelMetadata();

                // 模型预热：使用调用方传入的实际输入尺寸/batch，
                // 触发 kernel 编译与内存池（arena）分配，避免首次实际推理卡顿
                if (enableWarmUp)
                    WarmUp(warmUpWidth, warmUpHeight, warmUpBatch);

                OnnxLog.Info($"{LogPrefix} 模型已加载: {Path.GetFileName(modelPath)}，设备: {_deviceInfo}");
            }
            catch
            {
                // 清理半初始化会话，异常交由 Initialize 决定回退或抛出
                DisposeSession();
                throw;
            }

            deviceInfo = _deviceInfo;
            return driver;
        }

        /// <summary>
        /// 模型预热：用指定尺寸/batch 构造输入走完整推理管线（PreProcess → session.Run），
        /// 触发 CUDA/CPU 的 kernel 编译、内存池（arena）分配、权重页加载与预处理缓冲分配/首次触页，
        /// 把实际运行时前几帧的卡顿转移到模型加载阶段。
        /// ⚠️ CUDA 卷积 kernel 与输入 (batch, C, H, W) 硬绑定，预热形状必须与实际推理一致才有效；
        /// 静态模型由模型输入尺寸决定，动态模型/切片模型由调用方传入上次实际形状。
        /// width/height &lt;= 0 时回退默认尺寸解析；batch &lt;= 0 时按 1。
        /// 预热失败不影响模型加载（仅记录 Warn），不会抛出。不得与 RunOnnx 并发调用（共用预处理缓冲）。
        /// </summary>
        private void WarmUp(int width, int height, int batch)
        {
            if (_session == null)
            {
                OnnxLog.Warn($"{LogPrefix}: 模型尚未加载，忽略预热");
                return;
            }

            string previousInputShape = InputShape;
            try
            {
                if (width <= 0 || height <= 0)
                    ResolveWarmUpInputSize(out width, out height);
                if (batch <= 0)
                    batch = 1;

                // 预热图重复 batch 次组成输入列表（同一 Mat 引用，PreProcess 不修改输入图），
                // 与真实推理共用同一条管线：LetterBox 缓冲、通道转换、复用 Tensor 缓冲全部
                // 按实际形状分配并完成首次触页。默认全零；个别模型的空结果会踩到不支持的算子，由子类换图。
                using var warmMat = CreateWarmUpMat(height, width);
                var inputMats = new List<Mat>(batch);
                for (int i = 0; i < batch; i++)
                    inputMats.Add(warmMat);
                var inputValues = PreProcess(inputMats, out _);

                string actualShape = InputShape; // PreProcess 追加写入的真实张量形状（含 batch）

                var sw = System.Diagnostics.Stopwatch.StartNew();
                // 连续多次预热：首次触发 kernel 编译与内存池分配，后续轮次补足尚未触发的初始化；
                // 预热结果仅用于触发计算图初始化，丢弃
                const int warmUpRounds = 3;
                for (int i = 0; i < warmUpRounds; i++)
                {
                    using var outputs = _session.Run(inputValues);
                }
                sw.Stop();

                _warmUpDone = true;
                _warmedUpWidth = width;
                _warmedUpHeight = height;
                _warmedUpBatch = batch;

                OnnxLog.Info($"{LogPrefix}: 模型预热完成，{warmUpRounds} 次共耗时 {sw.ElapsedMilliseconds}ms，输入 {actualShape}，设备: {_deviceInfo}");
            }
            catch (Exception ex)
            {
                OnnxLog.Warn($"{LogPrefix}: 模型预热失败（不影响模型加载）: {ex.Message}");
            }
            finally
            {
                InputShape = previousInputShape;
            }
        }

        /// <summary>
        /// 构造预热输入图。默认全零，只为触发 kernel 编译与缓冲分配。
        /// 子类若在「零候选 / 空张量」上会走到当前执行提供者不支持的算子，应改成能走出正常分支的图。
        /// 返回的 Mat 由 <see cref="WarmUp"/> 释放。
        /// </summary>
        protected virtual Mat CreateWarmUpMat(int height, int width)
        {
            return new Mat(height, width, MatType.CV_8UC3, Scalar.All(0));
        }

        /// <summary>
        /// 判断当前会话是否需要按新形状预热：从未预热，或传入的正尺寸/batch 与上次预热不同。
        /// </summary>
        private bool NeedsWarmUp(int width, int height, int batch)
        {
            if (!_warmUpDone)
                return true;
            if (width > 0 && height > 0 && (width != _warmedUpWidth || height != _warmedUpHeight))
                return true;
            if (batch > 0 && batch != _warmedUpBatch)
                return true;
            return false;
        }

        /// <summary>
        /// 调用方未提供实际输入尺寸时的预热兜底：切片模型 = metadata 的 slice_w/slice_h；
        /// 静态模型 = 模型固定输入尺寸；动态模型 = metadata imgsz（缺失时 640）。
        /// 子类可重写为更合适的默认值。
        /// </summary>
        protected virtual void ResolveWarmUpInputSize(out int width, out int height)
        {
            // 切片模型：调用方未保存实际形状时，优先按模型 metadata 的切片尺寸预热。
            // 切片可能来自模型 metadata（工具配置里 SliceEnabled 未必开启），不能只看工具配置。
            if (_modelMetadata?.Slice == true
                && _modelMetadata.SliceW > 0 && _modelMetadata.SliceH > 0)
            {
                width = _modelMetadata.SliceW;
                height = _modelMetadata.SliceH;
                return;
            }

            if (_modelMetadata?.IsDynamic == true)
            {
                var imgsz = _modelMetadata.Imgsz;
                if (imgsz != null && imgsz.Length >= 2)
                {
                    height = imgsz[0];
                    width = imgsz[1];
                }
                else if (imgsz != null && imgsz.Length == 1)
                {
                    width = imgsz[0];
                    height = imgsz[0];
                }
                else
                {
                    width = 640;
                    height = 640;
                }
                return;
            }

            width = _modelInputWidth > 0 ? _modelInputWidth : 640;
            height = _modelInputHeight > 0 ? _modelInputHeight : 640;
        }

        private void DisposeSession()
        {
            if (_session != null)
            {
                try { _session.Dispose(); }
                catch (Exception ex) { OnnxLog.Warn($"释放 ONNX 会话异常: {ex.Message}"); }
                finally { _session = null; }
            }

            // 会话已不存在，预热状态失效；下次建会话后需重新预热
            _warmUpDone = false;
            _warmedUpWidth = 0;
            _warmedUpHeight = 0;
            _warmedUpBatch = 0;
        }

        /// <summary>
        /// 释放当前会话并清空加载信息，使下一次 <see cref="Initialize"/> 强制重建。
        /// <see cref="Initialize"/> 只按模型路径判断复用，不感知 Provider/推理参数变化。
        /// 不释放复用缓冲/张量缓存：新会话按尺寸/类型自动复用或重建。
        /// </summary>
        protected void ResetSession()
        {
            DisposeSession();
            _loadedModelPath = null;
            _deviceInfo = null;
            _provider = default;
        }

        public virtual void Dispose()
        {
            DisposeSession();
            _cachedTensor = null;
            _cachedTensor16 = null;
            DisposeMatBufs(_lbResizeBufs);
            DisposeMatBufs(_lbFinalBufs);
            DisposeMatBufs(_lbConvertBufs);
            ClearLastPreprocessedImages();
            _fillTemp?.Dispose();
            _fillTemp = null;
            for (int i = 0; i < _splitChannelBufs.Length; i++)
            {
                _splitChannelBufs[i]?.Dispose();
                _splitChannelBufs[i] = null;
            }
        }

        /// <summary>释放上一轮预处理快照。</summary>
        private void ClearLastPreprocessedImages()
        {
            DisposeMatBufs(_lastPreprocessedImages);
        }

        /// <summary>
        /// 将本批预处理结果 Clone 追加到 <see cref="LastPreprocessedImages"/>（不持有复用缓冲引用）。
        /// </summary>
        private void CapturePreprocessedImages(List<Mat> processedMats)
        {
            if (!_capturePreprocessedImages || !CapturePreprocessedSnapshot || processedMats == null)
                return;

            foreach (var mat in processedMats)
            {
                if (mat != null && !mat.Empty())
                    _lastPreprocessedImages.Add(mat.Clone());
            }
        }

        /// <summary>逐个释放复用缓冲 Mat 并清空列表</summary>
        private static void DisposeMatBufs(List<Mat> bufs)
        {
            foreach (var mat in bufs)
                mat?.Dispose();
            bufs.Clear();
        }

        /// <summary>当前是否持有已初始化的 ONNX 会话（供子类实现 IsLoaded 等状态）。</summary>
        protected bool HasSession => _session != null;

        public List<OnnxTensorInfo> GetInputInfo() => _inputInfo;
        public List<OnnxTensorInfo> GetOutputInfo() => _outputInfo;

        /// <summary>
        /// 模型元数据（含 Ultralytics 附加参数 names/stride/imgsz/task 等），供前后处理使用。
        /// 未初始化时返回 null。
        /// </summary>
        public OnnxModelMetadata ModelMetadata => _modelMetadata;

        /// <summary>
        /// 解析 ONNX 模型的输入/输出元数据：自动识别输入布局（NCHW / NHWC）和尺寸，
        /// 并解析 Ultralytics/YOLO 导出的附加 metadata_props（names/stride/imgsz 等）。
        /// 输入维度必须为 4 维，否则抛出 <see cref="InvalidOperationException"/>。
        /// </summary>
        private void ParseModelMetadata()
        {
            var metadata = new OnnxModelMetadata
            {
                InputInfo = new List<OnnxTensorInfo>(),
                OutputInfo = new List<OnnxTensorInfo>()
            };

            // 解析输入
            foreach (var kvp in _session.InputMetadata)
            {
                metadata.InputInfo.Add(new OnnxTensorInfo
                {
                    Name = kvp.Key,
                    Shape = kvp.Value.Dimensions,
                    DataType = kvp.Value.ElementType.ToString()
                });
            }

            // 解析输出
            foreach (var kvp in _session.OutputMetadata)
            {
                metadata.OutputInfo.Add(new OnnxTensorInfo
                {
                    Name = kvp.Key,
                    Shape = kvp.Value.Dimensions,
                    DataType = kvp.Value.ElementType.ToString()
                });
            }

            // 从输入元数据自动识别模型布局和尺寸
            var firstInput = _session.InputMetadata.Values.First();
            var dims = firstInput.Dimensions;
            // 符号维度名（torch.onnx.export 的 dynamic_axes 参数以 dim_param 写入 ONNX 图，
            // 静态维度为 null，动态维度为符号名如 batch/height/width）
            var symbolicDims = firstInput.SymbolicDimensions;
            metadata.InputNodeName = _session.InputMetadata.Keys.First();

            // 输入张量元素类型：half=True 导出的模型输入节点为 Float16，
            // 推理时必须喂 Float16 张量，否则 session.Run 报 "metadata expected: Float16"
            _fp16Input = firstInput.ElementType == typeof(Float16);

            if (dims.Length == 4)
            {
                // 检测动态维度（任一空间/通道维度为 -1 或 0）
                metadata.IsDynamic = dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0;

                if (metadata.IsDynamic)
                {
                    // 布局从 dynamic_axes 的符号维度名推断（dim_param 由 ONNX 图直接暴露，
                    // 比解析 export args 字符串更可靠）：'height' 轴索引 1 → NHWC，索引 2 → NCHW；
                    // 无法推断时默认 NCHW；输入尺寸在运行时按图像自适应
                    metadata.InputMode = InputMode.NCHW;
                    if (IndexOfSymbolicAxis(symbolicDims, "height") == 1)
                        metadata.InputMode = InputMode.NHWC;
                    // 尽力提取已知的通道数：NCHW 动态时在 dims[1]，NHWC 动态时在 dims[3]
                    if (dims[1] > 0 && dims[1] <= 4) metadata.InputChannels = dims[1];
                    else if (dims[3] > 0 && dims[3] <= 4) metadata.InputChannels = dims[3];
                }
                else if (dims[3] <= 4 && dims[1] > 4)
                {
                    // NHWC: [N, H, W, C]
                    metadata.InputMode = InputMode.NHWC;
                    metadata.InputHeight = dims[1];
                    metadata.InputWidth = dims[2];
                    metadata.InputChannels = dims[3];
                }
                else
                {
                    // NCHW: [N, C, H, W]
                    metadata.InputMode = InputMode.NCHW;
                    metadata.InputChannels = dims[1];
                    metadata.InputHeight = dims[2];
                    metadata.InputWidth = dims[3];
                }
            }
            else
            {
                OnnxLog.Error($"ONNX 模型输入维度不为 4，无法解析输入尺寸。维度: [{string.Join(", ", dims)}]");
                throw new InvalidOperationException($"ONNX 模型输入维度不为 4，无法解析输入尺寸");
            }

            // 解析 Ultralytics/YOLO 导出的附加 metadata_props（缺失字段使用默认值，不中断加载）
            try
            {
                ParseExtraMetadata(metadata, _session.ModelMetadata.CustomMetadataMap);
            }
            catch (Exception ex)
            {
                OnnxLog.Warn($"解析 ONNX 附加元数据失败（不影响模型加载）: {ex.Message}");
            }

            var extraInfo = metadata.Names?.Count > 0
                ? $", task={metadata.Task}, 类别数={metadata.Names.Count}"
                : (string.IsNullOrEmpty(metadata.Task) ? "" : $", task={metadata.Task}");
            if (metadata.Nms)
                extraInfo += ", nms=true(图内)";
            OnnxLog.Info($"ONNX 模型信息: 输入=[{string.Join(", ", dims)}], " +
                $"类型={(_fp16Input ? "fp16" : "fp32")}, 布局={metadata.InputMode}{(metadata.IsDynamic ? "(动态)" : "")}, 输出数={metadata.OutputInfo.Count}{extraInfo}");

            // 同步到实例字段
            _modelMetadata = metadata;
            _inputInfo = metadata.InputInfo;
            _outputInfo = metadata.OutputInfo;
            _inputMode = metadata.InputMode;
            _modelInputWidth = metadata.InputWidth;
            _modelInputHeight = metadata.InputHeight;
            _modelInputChannels = metadata.InputChannels;
            _inputNodeName = metadata.InputNodeName;
        }

        /// <summary>
        /// 解析 Ultralytics/YOLO 导出的 ONNX metadata_props（stride、task、names、imgsz 等）。
        /// 原始全量数据存入 <see cref="OnnxModelMetadata.RawMetadata"/>，解析结果统一存入
        /// <see cref="OnnxModelMetadata.ExtraParams"/> 字典（已知字段为强类型值，其余字段为原始字符串）。
        /// 各字段独立解析，单个字段失败时使用默认值，不影响模型加载。
        /// 子类可重写以扩展自定义元数据字段的解析（先调用 base 再补充）。
        /// </summary>
        protected virtual void ParseExtraMetadata(OnnxModelMetadata metadata, Dictionary<string, string> props)
        {
            if (props == null || props.Count == 0)
                return;

            metadata.RawMetadata = new Dictionary<string, string>(props);
            var extra = new Dictionary<string, object>();
            foreach (var kvp in props)
                extra[kvp.Key] = kvp.Value;

            // 字符串字段直接存原始值
            if (props.TryGetValue("task", out var task)) metadata.Task = task;
            if (props.TryGetValue("head", out var head)) metadata.Head = head;
            if (props.TryGetValue("args", out var args)) metadata.RawArgs = args;

            // 数值/数组/字典字段解析为强类型值后覆盖 ExtraParams 中的原始字符串
            if (props.TryGetValue("stride", out var stride) && int.TryParse(stride, out var strideValue))
            {
                metadata.Stride = strideValue;
                extra["stride"] = strideValue;
            }
            if (props.TryGetValue("batch", out var batch) && int.TryParse(batch, out var batchValue))
            {
                metadata.Batch = batchValue;
                extra["batch"] = batchValue;
            }
            if (props.TryGetValue("channels", out var channels) && int.TryParse(channels, out var channelsValue))
            {
                metadata.Channels = channelsValue;
                extra["channels"] = channelsValue;
            }
            if (props.TryGetValue("end2end", out var end2end) && bool.TryParse(end2end, out var end2endValue))
            {
                metadata.End2End = end2endValue;
                extra["end2end"] = end2endValue;
            }
            // nms=true：ONNX 图内置 NMS。RawArgs 为 Python dict 字面量（非标准 JSON），正则提取
            if (!string.IsNullOrEmpty(metadata.RawArgs))
            {
                var nmsMatch = Regex.Match(metadata.RawArgs, @"['""]nms['""]\s*:\s*(true|false)", RegexOptions.IgnoreCase);
                if (nmsMatch.Success && bool.TryParse(nmsMatch.Groups[1].Value, out var nmsValue))
                {
                    metadata.Nms = nmsValue;
                    extra["nms"] = nmsValue;
                }
            }
            if (props.TryGetValue("imgsz", out var imgsz))
            {
                var imgszValue = ParseIntArray(imgsz);
                metadata.Imgsz = imgszValue;
                if (imgszValue != null) extra["imgsz"] = imgszValue;
            }
            if (props.TryGetValue("names", out var names))
            {
                var namesValue = ParseClassNames(names);
                metadata.Names = namesValue;
                if (namesValue != null) extra["names"] = namesValue;
            }
            if (props.TryGetValue("kpt_shape", out var kptShape))
            {
                var kptShapeValue = ParseIntArray(kptShape);
                metadata.KptShape = kptShapeValue;
                if (kptShapeValue != null) extra["kpt_shape"] = kptShapeValue;
            }

            // OpenLY 在线切片参数（导出回调写入 metadata_props）
            if (props.TryGetValue("slice", out var sliceRaw))
            {
                bool sliceValue = ParseMetaBool(sliceRaw);
                metadata.Slice = sliceValue;
                extra["slice"] = sliceValue;
            }
            if (props.TryGetValue("slice_w", out var sliceW) && int.TryParse(sliceW, out var sliceWValue))
            {
                metadata.SliceW = sliceWValue;
                extra["slice_w"] = sliceWValue;
            }
            if (props.TryGetValue("slice_h", out var sliceH) && int.TryParse(sliceH, out var sliceHValue))
            {
                metadata.SliceH = sliceHValue;
                extra["slice_h"] = sliceHValue;
            }
            if (props.TryGetValue("slice_overlap_w_r", out var ow)
                && float.TryParse(ow, NumberStyles.Float, CultureInfo.InvariantCulture, out var owValue))
            {
                metadata.SliceOverlapWR = SliceOps.ClampOverlap(owValue);
                extra["slice_overlap_w_r"] = metadata.SliceOverlapWR;
            }
            if (props.TryGetValue("slice_overlap_h_r", out var oh)
                && float.TryParse(oh, NumberStyles.Float, CultureInfo.InvariantCulture, out var ohValue))
            {
                metadata.SliceOverlapHR = SliceOps.ClampOverlap(ohValue);
                extra["slice_overlap_h_r"] = metadata.SliceOverlapHR;
            }
            if (props.TryGetValue("slice_conf", out var sliceConf)
                && float.TryParse(sliceConf, NumberStyles.Float, CultureInfo.InvariantCulture, out var sliceConfValue))
            {
                metadata.SliceConf = sliceConfValue;
                extra["slice_conf"] = sliceConfValue;
            }
            if (props.TryGetValue("slice_match_metric", out var matchMetric) && !string.IsNullOrWhiteSpace(matchMetric))
            {
                metadata.SliceMatchMetric = matchMetric.Trim().ToUpperInvariant();
                extra["slice_match_metric"] = metadata.SliceMatchMetric;
            }
            if (props.TryGetValue("slice_match_threshold", out var matchThr)
                && float.TryParse(matchThr, NumberStyles.Float, CultureInfo.InvariantCulture, out var matchThrValue))
            {
                metadata.SliceMatchThreshold = matchThrValue;
                extra["slice_match_threshold"] = matchThrValue;
            }

            metadata.ExtraParams = extra;
        }

        /// <summary>
        /// 解析 metadata 布尔字段：true/1/yes/y（不区分大小写）为 true。
        /// </summary>
        protected static bool ParseMetaBool(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw))
                return false;
            var s = raw.Trim();
            return s.Equals("true", StringComparison.OrdinalIgnoreCase)
                || s.Equals("1", StringComparison.Ordinal)
                || s.Equals("yes", StringComparison.OrdinalIgnoreCase)
                || s.Equals("y", StringComparison.OrdinalIgnoreCase);
        }

        /// <summary>
        /// 解析本次推理实际使用的切片参数（整套替换，不按字段混用）：
        /// 调用方传入 <paramref name="caller"/> → 用调用方；
        /// 未传且模型 <c>slice=true</c> → 用 metadata；
        /// 两边都没有 → 返回 null（不切片）。
        /// </summary>
        protected SliceOptions ResolveSliceOptions(SliceOptions caller)
        {
            if (caller != null)
                return caller;

            if (_modelMetadata == null || !_modelMetadata.Slice)
                return null;

            int defaultSize = 256;
            var imgsz = _modelMetadata.Imgsz;
            if (imgsz != null && imgsz.Length > 0)
            {
                int maxImgsz = imgsz[0];
                if (imgsz.Length >= 2)
                    maxImgsz = Math.Max(imgsz[0], imgsz[1]);
                defaultSize = Math.Max(256, maxImgsz);
            }

            int w = _modelMetadata.SliceW > 0 ? _modelMetadata.SliceW : defaultSize;
            int h = _modelMetadata.SliceH > 0 ? _modelMetadata.SliceH : defaultSize;

            return new SliceOptions
            {
                SliceWidth = w,
                SliceHeight = h,
                OverlapWidthRatio = _modelMetadata.SliceOverlapWR > 0
                    ? _modelMetadata.SliceOverlapWR : 0.25f,
                OverlapHeightRatio = _modelMetadata.SliceOverlapHR > 0
                    ? _modelMetadata.SliceOverlapHR : 0.25f,
                SliceScoreThreshold = _modelMetadata.SliceConf > 0
                    ? _modelMetadata.SliceConf : 0.01f,
                MatchMetric = string.IsNullOrWhiteSpace(_modelMetadata.SliceMatchMetric)
                    ? "IOS" : _modelMetadata.SliceMatchMetric,
                MatchThreshold = _modelMetadata.SliceMatchThreshold > 0
                    ? _modelMetadata.SliceMatchThreshold : 0.5f
            };
        }

        /// <summary>
        /// 根据切片参数与模型 imgsz 解析实际切片宽高（&lt;=0 时用 max(256, imgsz)）。
        /// </summary>
        protected (int sliceW, int sliceH) ResolveSliceSize(SliceOptions options)
        {
            int defaultSize = 256;
            var imgsz = _modelMetadata?.Imgsz;
            if (imgsz != null && imgsz.Length > 0)
            {
                int maxImgsz = imgsz[0];
                if (imgsz.Length >= 2)
                    maxImgsz = Math.Max(imgsz[0], imgsz[1]);
                defaultSize = Math.Max(256, maxImgsz);
            }
            else if (_modelInputWidth > 0 && _modelInputHeight > 0)
            {
                defaultSize = Math.Max(256, Math.Max(_modelInputWidth, _modelInputHeight));
            }

            int w = options.SliceWidth > 0 ? options.SliceWidth : defaultSize;
            int h = options.SliceHeight > 0 ? options.SliceHeight : defaultSize;
            return (w, h);
        }

        /// <summary>
        /// 读取模型任务（classify / segment / semantic / detect / pose / obb）。
        /// 优先用 metadata_props 的 task；没有 task 时按输出张量结构判断。
        /// 仍无法判断时返回 null。关闭图优化、不做预热，供导入前校验。
        /// </summary>
        /// <param name="modelPath">ONNX 模型文件路径</param>
        public static string ReadModelTask(string modelPath)
        {
            if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
                throw new FileNotFoundException($"ONNX 模型不存在: {modelPath}");

            using var options = new SessionOptions();
            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            options.AppendExecutionProvider_CPU();
            options.IntraOpNumThreads = 1;
            options.InterOpNumThreads = 1;

            using var session = new InferenceSession(modelPath, options);
            var props = session.ModelMetadata?.CustomMetadataMap;
            if (props != null && props.TryGetValue("task", out var task) && !string.IsNullOrWhiteSpace(task))
                return task.Trim();

            // pose 即使没写 task，kpt_shape 也足以和检测头区分开
            if (props != null && props.TryGetValue("kpt_shape", out var kptShape) && !string.IsNullOrWhiteSpace(kptShape))
            {
                OnnxLog.Info($"模型未声明 task，按 kpt_shape 识别为 pose: {Path.GetFileName(modelPath)}");
                return "pose";
            }

            string inferred = InferTaskFromOutputs(session);
            if (!string.IsNullOrEmpty(inferred))
                OnnxLog.Info($"模型未声明 task，按输出结构识别为 {inferred}: {Path.GetFileName(modelPath)}");
            else
                OnnxLog.Warn($"模型未声明 task，且无法从输出结构判断任务: {Path.GetFileName(modelPath)}");
            return inferred;
        }

        /// <summary>
        /// 按输出张量结构推断任务。只覆盖形状差异明确的情况：
        /// 分类为单个类别向量；实例分割是预测头加 proto（或端到端掩码点）；
        /// 语义分割是像素级图 [B, C, H, W] 或 [B, H, W]，没有检测头；
        /// 其余三维密集预测头（含无法与 detect 区分的 obb）视为 detect。
        /// </summary>
        private static string InferTaskFromOutputs(InferenceSession session)
        {
            var outputs = session.OutputMetadata;
            if (outputs == null || outputs.Count == 0)
                return null;

            var shapes = new List<int[]>(outputs.Count);
            foreach (var meta in outputs.Values)
                shapes.Add(meta?.Dimensions ?? Array.Empty<int>());

            // 实例分割：预测头 + proto。只有像素图、没有检测头的不算。
            if (HasInstanceSegmentHead(shapes))
                return "segment";

            if (shapes.Count == 1)
            {
                var dims = shapes[0];
                if (dims.Length <= 2)
                    return "classify";

                // [B, nc, 1, 1] 的分类 logits
                if (dims.Length == 4 && dims[2] == 1 && dims[3] == 1)
                    return "classify";

                if (dims.Length == 4 && IsSemanticVolume(dims))
                    return "semantic";

                if (dims.Length == 3)
                {
                    if (IsSemanticSpatialMap(dims[1], dims[2]))
                        return "semantic";
                    return InferRank3Task(dims);
                }

                return null;
            }

            // logits + argmax 这类多输出，每一路都是像素图
            if (shapes.TrueForAll(IsSemanticOutput))
                return "semantic";

            return null;
        }

        /// <summary>
        /// 实例分割需要同时有 proto 和三维预测头。语义分割的像素图不能算预测头。
        /// </summary>
        private static bool HasInstanceSegmentHead(List<int[]> shapes)
        {
            bool proto = false;
            bool head = false;
            foreach (var dims in shapes)
            {
                if (IsSegmentProto(dims))
                    proto = true;
                else if (dims != null && dims.Length == 3 && !IsSemanticSpatialMap(dims[1], dims[2]))
                    head = true;
            }
            return proto && head;
        }

        /// <summary>单个输出是否为语义分割图（类别 logits 或逐像素类别图）。</summary>
        private static bool IsSemanticOutput(int[] dims)
        {
            if (dims == null)
                return false;
            if (dims.Length == 4)
                return IsSemanticVolume(dims);
            if (dims.Length == 3)
                return IsSemanticSpatialMap(dims[1], dims[2]);
            return false;
        }

        /// <summary>
        /// 语义分割体：[B, C, H, W] 或 [B, H, W, C]。空间维大于 1 或为动态维。
        /// [B, C, 1, 1] 是分类，由调用方先排除。
        /// </summary>
        private static bool IsSemanticVolume(int[] dims)
        {
            if (dims == null || dims.Length != 4)
                return false;
            if (dims[2] == 1 && dims[3] == 1)
                return false;
            return (IsSpatialAxis(dims[2]) && IsSpatialAxis(dims[3]))
                || (IsSpatialAxis(dims[1]) && IsSpatialAxis(dims[2]));
        }

        /// <summary>空间维：动态（负值）或边长大于 1。</summary>
        private static bool IsSpatialAxis(int dim) => dim < 0 || dim > 1;

        /// <summary>
        /// 逐像素类别图 [B, H, W]：两边都像图像边长，且长宽比接近。
        /// 检测头的 anchor 维和特征维数量级差很大，不会落在这里。
        /// </summary>
        private static bool IsSemanticSpatialMap(int height, int width)
        {
            if (height <= 1 || width <= 1)
                return false;
            int max = Math.Max(height, width);
            int min = Math.Min(height, width);
            return min >= 32 && max <= min * 4;
        }

        /// <summary>
        /// proto 掩码原型：[B, nm, H, W]。nm 为掩码通道（常见 32），H/W 为空间尺寸或动态维。
        /// </summary>
        private static bool IsSegmentProto(int[] dims)
        {
            if (dims == null || dims.Length != 4)
                return false;

            int channels = dims[1];
            int height = dims[2];
            int width = dims[3];
            if (channels <= 0 || channels > 256)
                return false;

            if (height < 0 && width < 0)
                return true;
            return height > 1 && width > 1;
        }

        /// <summary>
        /// 三维输出 [B, A, C]。
        /// anchor 维大于特征维（或 anchor 为动态维）是密集预测头，记为 detect。
        /// [B, max_det, 6] 是图内 NMS / 端到端检测；特征列不少于 12（框 + 至少 3 个掩码点）记为端到端分割。
        /// </summary>
        private static string InferRank3Task(int[] dims)
        {
            int d1 = dims[1];
            int d2 = dims[2];

            // [-1, features, -1] 或 [-1, -1, features]：特征维已知、anchor 维动态
            if (d2 < 0 && d1 > 4)
                return "detect";
            if (d1 < 0 && d2 > 4 && d2 < 512)
                return "detect";
            if (d1 < 0 || d2 < 0)
                return null;

            // [B, features, anchors]
            if (d2 > d1 && d1 > 4)
                return "detect";

            // [B, anchors 或 max_det, features]
            if (d1 > d2 && d2 > 4)
            {
                if (d1 <= 1000)
                {
                    if (d2 == 6)
                        return "detect";
                    if (d2 >= 12)
                        return "segment";
                    return null;
                }
                return "detect";
            }

            return null;
        }

        /// <summary>
        /// 在符号维度名数组（NodeMetadata.SymbolicDimensions，静态维度为 null）中
        /// 查找指定符号名（不区分大小写）的轴索引，未找到返回 -1。
        /// </summary>
        private static int IndexOfSymbolicAxis(string[] symbolicDims, string name)
        {
            if (symbolicDims == null)
                return -1;

            for (int i = 0; i < symbolicDims.Length; i++)
            {
                if (string.Equals(symbolicDims[i], name, StringComparison.OrdinalIgnoreCase))
                    return i;
            }
            return -1;
        }

        /// <summary>
        /// 解析 Ultralytics names 元数据为类别 ID → 名称字典。
        /// 兼容两种格式：Python str(dict) 形式 {0: 'person', 1: 'bicycle'}（单引号，非标准 JSON）
        /// 和标准 JSON 形式 {"0": "person", "1": "bicycle"}。
        /// </summary>
        protected static Dictionary<int, string> ParseClassNames(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw))
                return null;

            var result = new Dictionary<int, string>();
            try
            {
                // 优先正则提取 Python dict 字面量（键为整数、值为单引号字符串）
                foreach (Match m in Regex.Matches(raw, @"(\d+)\s*:\s*'([^']*)'"))
                {
                    if (int.TryParse(m.Groups[1].Value, out int id))
                        result[id] = m.Groups[2].Value;
                }

                // 正则无匹配时尝试标准 JSON（新版 Ultralytics 可能以 json.dumps 存储）
                if (result.Count == 0)
                {
                    var dict = JsonConvert.DeserializeObject<Dictionary<string, string>>(raw);
                    if (dict != null)
                    {
                        foreach (var kvp in dict)
                        {
                            if (int.TryParse(kvp.Key, out int id))
                                result[id] = kvp.Value;
                        }
                    }
                }
            }
            catch
            {
                // 解析失败返回 null，调用方回退到默认行为
            }

            return result.Count > 0 ? result : null;
        }

        /// <summary>
        /// 解析形如 "[640, 640]" 或 "640" 的整型数组元数据（Ultralytics imgsz/kpt_shape）。
        /// 解析失败返回 null。
        /// </summary>
        protected static int[] ParseIntArray(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw))
                return null;

            var parts = raw.Trim('[', ']').Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            var result = new List<int>();
            foreach (var part in parts)
            {
                if (int.TryParse(part.Trim(), out int value))
                    result.Add(value);
            }

            return result.Count > 0 ? result.ToArray() : null;
        }

        /// <summary>
        /// 获取或创建与输入 Mat 尺寸及 batch 数匹配的 DenseTensor（复用缓冲区，避免每帧分配）。
        /// 批量推理时 batchCount = 输入图像数；单图推理 batchCount = 1。
        /// </summary>
        private DenseTensor<float> GetOrCreateTensor(int batchCount, Mat mat)
        {
            int h = mat.Height, w = mat.Width, c = mat.Channels();

            if (_cachedTensor != null && TensorShapeMatches(_cachedTensor.Dimensions, batchCount, h, w, c))
                return _cachedTensor;

            _cachedTensor = _inputMode == InputMode.NHWC
                ? new DenseTensor<float>(new[] { batchCount, h, w, c })
                : new DenseTensor<float>(new[] { batchCount, c, h, w });
            return _cachedTensor;
        }

        /// <summary>
        /// 判断缓存张量的形状是否与本次输入一致。不能只比较 Buffer 长度：
        /// 动态 H/W 模型下 256×512 与 512×256 像素数相同，只按长度复用会喂错形状。
        /// </summary>
        private bool TensorShapeMatches(ReadOnlySpan<int> dims, int batchCount, int h, int w, int c)
        {
            if (dims.Length != 4 || dims[0] != batchCount)
                return false;

            return _inputMode == InputMode.NHWC
                ? dims[1] == h && dims[2] == w && dims[3] == c
                : dims[1] == c && dims[2] == h && dims[3] == w;
        }

        /// <summary>
        /// 获取或创建与输入 Mat 尺寸及 batch 数匹配的 Float16 DenseTensor（fp16 输入模型专用，复用缓冲区避免每帧分配）。
        /// </summary>
        private DenseTensor<Float16> GetOrCreateTensor16(int batchCount, Mat mat)
        {
            int h = mat.Height, w = mat.Width, c = mat.Channels();

            if (_cachedTensor16 != null && TensorShapeMatches(_cachedTensor16.Dimensions, batchCount, h, w, c))
                return _cachedTensor16;

            _cachedTensor16 = _inputMode == InputMode.NHWC
                ? new DenseTensor<Float16>(new[] { batchCount, h, w, c })
                : new DenseTensor<Float16>(new[] { batchCount, c, h, w });
            return _cachedTensor16;
        }

        /// <summary>
        /// 获取或创建填充管线复用的中间缓冲 Mat（NHWC 路径 BGR→RGB 的 8U 临时图）。
        /// 按尺寸和类型复用，避免每帧大块分配。
        /// </summary>
        private Mat GetOrCreateFillTemp(int height, int width, MatType type)
        {
            if (_fillTemp != null && _fillTemp.Height == height && _fillTemp.Width == width && _fillTemp.Type() == type)
                return _fillTemp;

            _fillTemp?.Dispose();
            _fillTemp = new Mat(height, width, type);
            return _fillTemp;
        }

        /// <summary>
        /// 获取或创建 NCHW 填充按通道抽取（ExtractChannel）用的单通道 8U 缓冲（按尺寸复用，避免每帧分配）。
        /// </summary>
        private Mat GetOrCreateChannelBuf(int channelIndex, int height, int width)
        {
            var buf = _splitChannelBufs[channelIndex];
            if (buf != null && buf.Height == height && buf.Width == width && buf.Type() == MatType.CV_8UC1)
                return buf;

            buf?.Dispose();
            buf = new Mat(height, width, MatType.CV_8UC1);
            _splitChannelBufs[channelIndex] = buf;
            return buf;
        }

        /// <summary>
        /// 将 Mat 的像素数据填入已有 DenseTensor 的指定 batch 槽位（原地覆写，无分配）。
        /// 布局由 _inputMode 决定（与 GetOrCreateTensor 构建的张量保持一致）；
        /// 3 通道按 BGR→RGB 填充，1 通道直接填充灰度值。
        /// 通道数由 PreProcess 统一为模型 Channels 参数（1 或 3）。
        /// 使用 OpenCV 原生管线（ConvertTo/ExtractChannel/CvtColor，SIMD 加速）替代逐像素托管循环：
        /// fixed 固定张量缓冲后用 Mat.FromPixelData 零拷贝包装目标平面，全程无托管逐元素写。
        /// </summary>
        /// <param name="batchIndex">batch 槽位索引（批量推理时按输入图像顺序递增）</param>
        private void FillTensorFromMat(Mat mat, DenseTensor<float> tensor, int batchIndex)
        {
            int height = mat.Height, width = mat.Width, channels = mat.Channels();
            bool isNHWC = _inputMode == InputMode.NHWC;

            unsafe
            {
                fixed (float* p = tensor.Buffer.Span)
                {
                    if (channels == 1)
                    {
                        // 单通道：NCHW [N,1,H,W] 与 NHWC [N,H,W,1] 线性布局相同，直接平面包装 + ConvertTo 缩放
                        using var plane = Mat.FromPixelData(height, width, MatType.CV_32FC1,
                            (IntPtr)(p + batchIndex * height * width), 0);
                        mat.ConvertTo(plane, MatType.CV_32FC1, 1.0 / 255.0);
                        return;
                    }

                    if (isNHWC)
                    {
                        // NHWC：[N,H,W,C] 交错布局 = CV_32FC3，整幅包装一次 ConvertTo。
                        // BGR→RGB 写入缓存的 8U 临时图（原地 CvtColor 会内部分配临时缓冲），
                        // 且 8U 交换带宽小于 float 交换
                        var rgbTemp = GetOrCreateFillTemp(height, width, MatType.CV_8UC3);
                        Cv2.CvtColor(mat, rgbTemp, ColorConversionCodes.BGR2RGB);
                        using var wrapped = Mat.FromPixelData(height, width, MatType.CV_32FC3,
                            (IntPtr)(p + batchIndex * height * width * channels), 0);
                        rgbTemp.ConvertTo(wrapped, MatType.CV_32FC3, 1.0 / 255.0);
                        return;
                    }

                    // NCHW：[N,C,H,W] 平面布局，batch 槽位基址 = batchIndex * C * planeSize。
                    // 先把 8U 源图按通道抽成 3 个单通道缓冲（复用缓冲无分配，8U 源图仅 ~1.2MB，
                    // 常驻 L2 缓存，跨步读开销可忽略），再逐通道 ConvertTo 直写张量平面；
                    // 相比"转交错 float 缓冲后 ExtractChannel 跨步抽平面"（4.9MB 超出 L2，
                    // 跨步读真实吃内存带宽），数据流量约减半，且每个像素的浮点值与旧实现
                    // 逐位一致（同一 ConvertTo 公式）。BGR 源通道 0/1/2 → 张量 B/G/R 平面
                    int planeSize = height * width;
                    float* batchBase = p + batchIndex * channels * planeSize;
                    using var rPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase + planeSize * 0), 0);
                    using var gPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase + planeSize * 1), 0);
                    using var bPlane = Mat.FromPixelData(height, width, MatType.CV_32FC1, (IntPtr)(batchBase + planeSize * 2), 0);
                    GetOrCreateChannelBuf(0, height, width);
                    GetOrCreateChannelBuf(1, height, width);
                    GetOrCreateChannelBuf(2, height, width);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[0], 0);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[1], 1);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[2], 2);
                    _splitChannelBufs[0].ConvertTo(bPlane, MatType.CV_32FC1, 1.0 / 255.0);
                    _splitChannelBufs[1].ConvertTo(gPlane, MatType.CV_32FC1, 1.0 / 255.0);
                    _splitChannelBufs[2].ConvertTo(rPlane, MatType.CV_32FC1, 1.0 / 255.0);
                }
            }
        }

        /// <summary>
        /// 将 Mat 的像素数据填入已有的 Float16 DenseTensor 的指定 batch 槽位（原地覆写，无分配）。
        /// 逻辑与 <see cref="FillTensorFromMat"/> 完全一致，仅目标为 CV_16F 平面
        /// （Float16 与 OpenCV CV_16F 同为 IEEE 754 half 位布局，可零拷贝互包装）。
        /// </summary>
        /// <param name="batchIndex">batch 槽位索引（批量推理时按输入图像顺序递增）</param>
        private void FillTensorFromMat16(Mat mat, DenseTensor<Float16> tensor, int batchIndex)
        {
            int height = mat.Height, width = mat.Width, channels = mat.Channels();
            bool isNHWC = _inputMode == InputMode.NHWC;

            unsafe
            {
                fixed (Float16* p = tensor.Buffer.Span)
                {
                    if (channels == 1)
                    {
                        using var plane = Mat.FromPixelData(height, width, MatType.CV_16FC1,
                            (IntPtr)(p + batchIndex * height * width), 0);
                        mat.ConvertTo(plane, MatType.CV_16FC1, 1.0 / 255.0);
                        return;
                    }

                    if (isNHWC)
                    {
                        var rgbTemp = GetOrCreateFillTemp(height, width, MatType.CV_8UC3);
                        Cv2.CvtColor(mat, rgbTemp, ColorConversionCodes.BGR2RGB);
                        using var wrapped = Mat.FromPixelData(height, width, MatType.CV_16FC3,
                            (IntPtr)(p + batchIndex * height * width * channels), 0);
                        rgbTemp.ConvertTo(wrapped, MatType.CV_16FC3, 1.0 / 255.0);
                        return;
                    }

                    int planeSize = height * width;
                    Float16* batchBase = p + batchIndex * channels * planeSize;
                    using var rPlane = Mat.FromPixelData(height, width, MatType.CV_16FC1, (IntPtr)(batchBase + planeSize * 0), 0);
                    using var gPlane = Mat.FromPixelData(height, width, MatType.CV_16FC1, (IntPtr)(batchBase + planeSize * 1), 0);
                    using var bPlane = Mat.FromPixelData(height, width, MatType.CV_16FC1, (IntPtr)(batchBase + planeSize * 2), 0);
                    GetOrCreateChannelBuf(0, height, width);
                    GetOrCreateChannelBuf(1, height, width);
                    GetOrCreateChannelBuf(2, height, width);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[0], 0);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[1], 1);
                    Cv2.ExtractChannel(mat, _splitChannelBufs[2], 2);
                    _splitChannelBufs[0].ConvertTo(bPlane, MatType.CV_16FC1, 1.0 / 255.0);
                    _splitChannelBufs[1].ConvertTo(gPlane, MatType.CV_16FC1, 1.0 / 255.0);
                    _splitChannelBufs[2].ConvertTo(rPlane, MatType.CV_16FC1, 1.0 / 255.0);
                }
            }
        }

        /// <summary>
        /// 计算动态输入模型（IsDynamic）的单图 LetterBox 目标尺寸：
        /// 以 imgsz 为上限（Ultralytics imgsz 为 [h, w]），最小矩形 padding 补齐到 stride 倍数；
        /// 无 imgsz 时以图像自身尺寸补齐到 stride 倍数作为上限。
        /// 与 <see cref="AIUtils.LetterBox"/> auto 模式的最终输出尺寸一致。
        /// </summary>
        private OpenCvSharp.Size ComputeDynamicTargetSize(Mat inputMat)
        {
            int stride = _modelMetadata.Stride > 0 ? _modelMetadata.Stride : 32;
            var imgsz = _modelMetadata.Imgsz;
            int maxW, maxH;
            if (imgsz != null && imgsz.Length >= 2)
            {
                maxH = imgsz[0];
                maxW = imgsz[1];
            }
            else if (imgsz != null && imgsz.Length == 1)
            {
                maxW = imgsz[0];
                maxH = imgsz[0];
            }
            else
            {
                maxW = (int)Math.Ceiling(inputMat.Width / (double)stride) * stride;
                maxH = (int)Math.Ceiling(inputMat.Height / (double)stride) * stride;
            }

            double r = Math.Min((double)maxH / inputMat.Height, (double)maxW / inputMat.Width);
            int newUnpadW = (int)Math.Round(inputMat.Width * r);
            int newUnpadH = (int)Math.Round(inputMat.Height * r);
            // 最小矩形：padding 只补齐到 stride 倍数
            int dw = (maxW - newUnpadW) % stride;
            int dh = (maxH - newUnpadH) % stride;
            return new OpenCvSharp.Size(newUnpadW + dw, newUnpadH + dh);
        }

        /// <summary>
        /// 推理前处理（批量）：适配到模型输入尺寸 → 通道转换 → 构建 batch 输入 Tensor。
        /// 检测/分割为左上对齐 LetterBox；分类由子类按预处理类型选择中心裁剪或居中 LetterBox。
        /// 所有输入图统一到公共目标尺寸：静态模型 = 模型输入尺寸；
        /// 动态检测模型 = 各图 auto 目标尺寸的最大宽×最大高（padding 补齐到 stride 倍数）。
        /// 单图推理即 count==1 的批量推理（batch 维为 1）。
        /// 子类可重写以支持特殊输入（多输入节点、非图像输入等）。
        /// </summary>
        /// <param name="inputMats">输入图像列表（处理写入内部复用缓冲，不修改输入图）</param>
        /// <param name="lbParamsList">每张图的 LetterBox 几何参数（与输入顺序对齐），供后处理坐标映射使用</param>
        /// <returns>传给 session.Run 的输入值数组</returns>
        protected virtual NamedOnnxValue[] PreProcess(List<Mat> inputMats, out List<LetterBoxParams> lbParamsList)
        {
            // 1. 计算公共目标尺寸：静态模型用输入节点尺寸；动态检测模型取各图 auto 目标的最大宽高。
            //    分类重写为固定 imgsz（中心裁剪尺寸，或 LetterBox 的填充目标尺寸）。
            ResolveCommonInputSize(inputMats, out int commonW, out int commonH);

            lbParamsList = new List<LetterBoxParams>(inputMats.Count);

            // 2. 每图适配到公共尺寸（检测/分割 LetterBox；分类子类为中心裁剪或居中 LetterBox），
            //    再根据模型 Channels 参数统一输入通道数（未解析到时默认 3 通道）
            //    1/3/4 通道输入 → 模型的 1/3 通道，避免 4 通道 BGRA 或灰度图与模型不匹配。
            //    处理结果写入内部复用缓冲（不修改输入图，工具侧可继续复用原始图拼接/保存）
            int modelChannels = _modelInputChannels > 0 ? _modelInputChannels : 3;
            var processedMats = new List<Mat>(inputMats.Count);
            for (int i = 0; i < inputMats.Count; i++)
            {
                var lbParams = FitToInput(inputMats[i], commonW, commonH, i, out var processed);
                lbParamsList.Add(lbParams);

                int inputChannels = processed.Channels();
                if (inputChannels == 1 && modelChannels == 3)
                    processed = ConvertIntoBuffer(_lbConvertBufs, i, processed, MatType.CV_8UC3, ColorConversionCodes.GRAY2BGR);
                else if (inputChannels == 3 && modelChannels == 1)
                    processed = ConvertIntoBuffer(_lbConvertBufs, i, processed, MatType.CV_8UC1, ColorConversionCodes.BGR2GRAY);
                else if (inputChannels == 4 && modelChannels == 3)
                    processed = ConvertIntoBuffer(_lbConvertBufs, i, processed, MatType.CV_8UC3, ColorConversionCodes.BGRA2BGR);
                else if (inputChannels == 4 && modelChannels == 1)
                    processed = ConvertIntoBuffer(_lbConvertBufs, i, processed, MatType.CV_8UC1, ColorConversionCodes.BGRA2GRAY);
                processedMats.Add(processed);
            }

            // 3. 创建/复用输入 Tensor（batch 维 = 输入图像数，避免每帧大块分配 + GC pin 碎片化）
            //    fp16 输入模型喂 Float16 张量，fp32 输入模型喂 float 张量
            int batchCount = inputMats.Count;
            var modelInput = processedMats[0];
            ReportInputShape(batchCount, modelInput.Channels(), modelInput.Height, modelInput.Width);

            // 复用缓冲会被下一帧覆盖：Clone 快照供工具 Record 显示（RunOnnx 入口已清空上一轮）
            CapturePreprocessedImages(processedMats);

            if (_fp16Input)
            {
                var inputTensor = GetOrCreateTensor16(batchCount, processedMats[0]);
                for (int i = 0; i < batchCount; i++)
                    FillTensorFromMat16(processedMats[i], inputTensor, i);
                return new[] { NamedOnnxValue.CreateFromTensor(_inputNodeName, inputTensor) };
            }

            var inputTensorF32 = GetOrCreateTensor(batchCount, processedMats[0]);
            for (int i = 0; i < batchCount; i++)
                FillTensorFromMat(processedMats[i], inputTensorF32, i);
            return new[] { NamedOnnxValue.CreateFromTensor(_inputNodeName, inputTensorF32) };
        }

        /// <summary>
        /// 子类完全重写 <see cref="PreProcess"/> 时，登记本次送入模型的张量形状。
        /// 预热也会调用，但只在真实推理窗口写入 <see cref="LastInputWidth"/>。
        /// </summary>
        protected void ReportInputShape(int batchCount, int channels, int height, int width)
        {
            var shape = batchCount + "x" + channels + "x" + height + "x" + width;
            InputShape = string.IsNullOrEmpty(InputShape) ? shape : InputShape + "," + shape;
            if (_capturePreprocessedImages)
            {
                LastInputWidth = width;
                LastInputHeight = height;
                LastInputBatch = batchCount;
            }
        }

        /// <summary>
        /// 计算本批图像的公共输入尺寸。静态模型取输入节点宽高；
        /// 动态模型取各图 LetterBox auto 目标尺寸的最大宽和高，保证一次批量推理。
        /// </summary>
        protected virtual void ResolveCommonInputSize(List<Mat> inputMats, out int commonW, out int commonH)
        {
            if (_modelMetadata?.IsDynamic == true)
            {
                commonW = 0;
                commonH = 0;
                foreach (var mat in inputMats)
                {
                    var size = ComputeDynamicTargetSize(mat);
                    commonW = Math.Max(commonW, size.Width);
                    commonH = Math.Max(commonH, size.Height);
                }
                return;
            }

            commonW = _modelInputWidth;
            commonH = _modelInputHeight;
        }

        /// <summary>
        /// 将单图适配到模型输入尺寸，写入复用缓冲，不修改输入图。
        /// 检测/分割为左上对齐 LetterBox；分类重写为中心裁剪或居中 LetterBox。
        /// </summary>
        protected virtual LetterBoxParams FitToInput(Mat src, int targetWidth, int targetHeight, int index, out Mat result)
        {
            return LetterBoxIntoBuffers(src, targetWidth, targetHeight, index, out result);
        }

        /// <summary>
        /// 按槽位索引获取或创建复用缓冲 Mat（尺寸/类型不匹配时重建）。
        /// </summary>
        protected static Mat GetOrCreateBuf(List<Mat> bufs, int index, int height, int width, MatType type)
        {
            while (bufs.Count <= index)
                bufs.Add(null);

            var buf = bufs[index];
            if (buf != null && buf.Height == height && buf.Width == width && buf.Type() == type)
                return buf;

            buf?.Dispose();
            buf = new Mat(height, width, type);
            bufs[index] = buf;
            return buf;
        }

        /// <summary>
        /// LetterBox 写入复用缓冲（auto=false、scaleFill=false、scaleUp=true，与 <see cref="AIUtils.LetterBox"/> 一致）：
        /// 缩放写 resize 槽位 → CopyMakeBorder 写 final 槽位，输入图不被修改。
        /// <paramref name="center"/> 为 false 时灰边只加在右侧和底部（检测默认）；
        /// 为 true 时按 Ultralytics / OpenLY <c>ClassifyLetterBox</c> 居中：
        /// top/left = round(pad/2 - 0.1)，bottom/right = round(pad/2 + 0.1)，填充值 114。
        /// </summary>
        protected LetterBoxParams LetterBoxIntoBuffers(Mat src, int targetWidth, int targetHeight, int index, out Mat result, bool center = false)
        {
            int imh = src.Height, imw = src.Width;
            int newH = targetHeight, newW = targetWidth;

            double r = Math.Min((double)newH / imh, (double)newW / imw);
            int newUnpadW = (int)Math.Round(imw * r);
            int newUnpadH = (int)Math.Round(imh * r);
            double dw = newW - newUnpadW;
            double dh = newH - newUnpadH;

            int top, bottom, left, right;
            if (center)
            {
                double dwHalf = dw / 2.0;
                double dhHalf = dh / 2.0;
                top = (int)Math.Round(dhHalf - 0.1);
                bottom = (int)Math.Round(dhHalf + 0.1);
                left = (int)Math.Round(dwHalf - 0.1);
                right = (int)Math.Round(dwHalf + 0.1);
            }
            else
            {
                top = 0;
                bottom = (int)Math.Round(dh + 0.1);
                left = 0;
                right = (int)Math.Round(dw + 0.1);
            }

            Mat finalBuf = GetOrCreateBuf(_lbFinalBufs, index, newH, newW, src.Type());
            if (imw != newUnpadW || imh != newUnpadH)
            {
                var resizeBuf = GetOrCreateBuf(_lbResizeBufs, index, newUnpadH, newUnpadW, src.Type());
                Cv2.Resize(src, resizeBuf, new Size(newUnpadW, newUnpadH), 0, 0, InterpolationFlags.Linear);
                Cv2.CopyMakeBorder(resizeBuf, finalBuf, top, bottom, left, right,
                    BorderTypes.Constant, new Scalar(114, 114, 114));
            }
            else
            {
                Cv2.CopyMakeBorder(src, finalBuf, top, bottom, left, right,
                    BorderTypes.Constant, new Scalar(114, 114, 114));
            }

            result = finalBuf;
            return new LetterBoxParams
            {
                OrigShape = (imh, imw),
                NewShape = (newH, newW),
                Ratio = (r, r),
                NewUnpad = (newUnpadW, newUnpadH),
                Top = top,
                Bottom = bottom,
                Left = left,
                Right = right
            };
        }

        /// <summary>
        /// 通道转换写入复用缓冲（原地 CvtColor 在通道数变化时会内部分配临时缓冲）。
        /// </summary>
        private static Mat ConvertIntoBuffer(List<Mat> bufs, int index, Mat src, MatType targetType, ColorConversionCodes code)
        {
            var dst = GetOrCreateBuf(bufs, index, src.Height, src.Width, targetType);
            Cv2.CvtColor(src, dst, code);
            return dst;
        }

        /// <summary>
        /// 推理后处理：解析 session.Run 输出为具体结果。
        /// 子类必须重写此方法实现各自模型的输出解析。
        /// </summary>
        /// <param name="outputs">推理输出张量列表（已由基类在 batch 级一次性转换为 float：
        /// fp16 输出转 float 仅一次，fp32 零拷贝引用原张量；按模型输出顺序排列）</param>
        /// <param name="lbParams">PreProcess 返回的该图 LetterBox 几何参数（用于坐标逆变换）</param>
        /// <param name="batchIndex">当前解析的图在 batch 中的索引（单图推理时为 0）</param>
        /// <param name="sourceImage">该图的原始输入图像（PreProcess 不修改输入图，可在此直接读取像素）</param>
        /// <param name="extraCount">附加列数量（如 seg 的 mask 系数个数），由派生类后处理提取后传入（默认 0）</param>
        protected abstract List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount = 0);

        /// <summary>
        /// 将推理输出张量转换为独立的托管 float DenseTensor。
        /// fp16 → float；fp32 从 OrtValue 包装的 native 缓冲拷贝；
        /// 语义分割等烘焙类别图常见 Int64/Int32，也一并转为 float（类别 ID 以浮点存储）。
        /// 必须拷贝：DisposableNamedOnnxValue.AsTensor 零拷贝引用 OrtValue 内存，
        /// 分割工具还会把 proto 挂到字段上；不拷贝则 Dispose Run 输出后仍钉住 native/CUDA 缓冲。
        /// </summary>
        protected static DenseTensor<float> ToFloatTensor(DisposableNamedOnnxValue value)
        {
            if (value == null)
                throw new ArgumentNullException(nameof(value));

            object raw = value.Value;

            if (raw is DenseTensor<Float16> t16)
            {
                var result = new DenseTensor<float>(t16.Dimensions.ToArray());
                var src = t16.Buffer.Span;
                var dst = result.Buffer.Span;
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = (float)src[i];
                return result;
            }

            if (raw is DenseTensor<float> t32)
            {
                var copy = new DenseTensor<float>(t32.Dimensions.ToArray());
                t32.Buffer.Span.CopyTo(copy.Buffer.Span);
                return copy;
            }

            // 语义分割 ONNX 常导出 Int64/Int32 烘焙类别图；AsTensor&lt;float&gt;() 对非 float 会返回 null
            if (raw is DenseTensor<long> t64)
                return ConvertNumericDenseToFloat(t64);
            if (raw is DenseTensor<int> tInt)
                return ConvertNumericDenseToFloat(tInt);
            if (raw is DenseTensor<short> tI16)
                return ConvertNumericDenseToFloat(tI16);
            if (raw is DenseTensor<byte> tU8)
                return ConvertNumericDenseToFloat(tU8);
            if (raw is DenseTensor<sbyte> tI8)
                return ConvertNumericDenseToFloat(tI8);
            if (raw is DenseTensor<uint> tU32)
                return ConvertNumericDenseToFloat(tU32);
            if (raw is DenseTensor<ulong> tU64)
                return ConvertNumericDenseToFloat(tU64);
            if (raw is DenseTensor<double> tDbl)
                return ConvertNumericDenseToFloat(tDbl);

            // 兜底：非 Dense 的 float Tensor
            var asFloat = value.AsTensor<float>();
            if (asFloat != null)
            {
                var dims = asFloat.Dimensions.ToArray();
                var copy = new DenseTensor<float>(dims);
                var dst = copy.Buffer.Span;
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = asFloat.GetValue(i);
                return copy;
            }

            string typeName = raw?.GetType().FullName ?? "null";
            throw new NotSupportedException(
                $"不支持的 ONNX 输出张量类型: {typeName}（名称={value.Name}）。仅支持 float/fp16/整型数值张量。");
        }

        /// <summary>将整型/双精度 DenseTensor 拷贝为 float（语义类别图等）。</summary>
        private static DenseTensor<float> ConvertNumericDenseToFloat<T>(DenseTensor<T> src)
            where T : struct, IConvertible
        {
            var result = new DenseTensor<float>(src.Dimensions.ToArray());
            var s = src.Buffer.Span;
            var d = result.Buffer.Span;
            for (int i = 0; i < d.Length; i++)
                d[i] = Convert.ToSingle(s[i]);
            return result;
        }

        /// <summary>
        /// 将推理输出集合一次性转换为独立的托管 float DenseTensor 列表：
        /// fp16/fp32 都拷贝到托管堆，随后即可 Dispose session.Run 的 OrtValue。
        /// 批量推理时在逐图 PostProcess 前调用一次，避免每张图重复转换整个 batch 张量。
        /// </summary>
        protected static List<DenseTensor<float>> ToFloatTensors(
            IReadOnlyCollection<DisposableNamedOnnxValue> results)
        {
            var list = new List<DenseTensor<float>>(results.Count);
            foreach (var value in results)
                list.Add(ToFloatTensor(value));
            return list;
        }

        /// <summary>
        /// 是否 batch 固定为 1 的模型：只看 ONNX 输入张量首维是否静态为 1。
        /// ⚠️ Ultralytics metadata 的 batch 只是导出时的 batch——dynamic=True 导出的模型
        /// 首维为 -1、可一次 Run 多图/多切片，metadata 里仍写 batch=1，不能据此判定不支持批量。
        /// 此类模型（首维静态 1）不支持一次 session.Run 推理多图，须逐图回退。
        /// </summary>
        private bool IsFixedBatch1Model()
        {

            var firstShape = _modelMetadata?.InputInfo?.FirstOrDefault()?.Shape;
            return firstShape != null && firstShape.Length > 0 && firstShape[0] == 1;
        }

        /// <summary>
        /// 执行完整 ONNX 批量推理：PreProcess → session.Run（低延迟 GC 模式）→ 逐图 PostProcess → 资源清理。
        /// 输入为图像列表，返回按输入顺序对齐的逐图结果（单图推理即 count==1 的批量推理）。
        /// batch 固定为 1 的模型内部自动回退逐图推理，调用方无感知。
        /// 耗时统计写入 <see cref="PreprocessMs"/> 等属性，由工具在运行结束后自行读取记录日志。
        /// </summary>
        /// <param name="inputMats">原始输入图像列表（为空时返回空结果列表）</param>
        /// <param name="ct">取消令牌</param>
        protected List<List<Detection>> RunOnnx(List<Mat> inputMats, CancellationToken ct)
        {
            if (_session == null)
                throw new InvalidOperationException("ONNX 会话未初始化，请先调用 Initialize()");

            // 耗时属性归零：统计本轮 RunOnnx 调用的完整耗时（batch=1 逐图回退时内部递归累加）
            PreprocessMs = 0;
            InferenceMs = 0;
            PostprocessMs = 0;
            InputShape = null;
            LastInputWidth = 0;
            LastInputHeight = 0;
            LastInputBatch = 0;
            ClearLastPreprocessedImages();
            return RunOnnxCore(inputMats, ct);
        }

        /// <summary>
        /// RunOnnx 内部实现：batch 固定为 1 的模型逐图回退时递归调用本方法，耗时累加不重置。
        /// </summary>
        private List<List<Detection>> RunOnnxCore(List<Mat> inputMats, CancellationToken ct)
        {
            var allResults = new List<List<Detection>>();
            if (inputMats == null || inputMats.Count == 0)
                return allResults;

            ct.ThrowIfCancellationRequested();

            // batch 固定为 1 的模型：内部逐图推理（工具层无感知）
            if (inputMats.Count > 1 && IsFixedBatch1Model())
            {
                foreach (var mat in inputMats)
                    allResults.AddRange(RunOnnxCore(new List<Mat> { mat }, ct));
                return allResults;
            }

            // 整条管线（预处理 + 推理 + 解析）期间抑制 GC Gen2 回收：
            // 预处理是分配最密集的阶段（LetterBox 临时缓冲），窗口扩大后 Gen2 回收
            // 不再与 CUDA 流争抢，减少预处理耗时的不稳定抖动
            var oldGCLatency = System.Runtime.GCSettings.LatencyMode;
            System.Runtime.GCSettings.LatencyMode = System.Runtime.GCLatencyMode.SustainedLowLatency;
            try
            {
                // 1. 前处理：每图 LetterBox 到公共尺寸 + 通道转换 + batch 输入 Tensor 构建
                var preprocessStart = System.Diagnostics.Stopwatch.StartNew();
                _capturePreprocessedImages = true;
                NamedOnnxValue[] inputValues;
                List<LetterBoxParams> lbParamsList;
                try
                {
                    inputValues = PreProcess(inputMats, out lbParamsList);
                }
                finally
                {
                    _capturePreprocessedImages = false;
                }
                var preprocessMs = preprocessStart.Elapsed.TotalMilliseconds;
                PreprocessMs += preprocessMs;

                ct.ThrowIfCancellationRequested();

                // 2. 推理。Run 输出的 DisposableNamedOnnxValue 零拷贝包装 OrtValue
                //    （native/CUDA 缓冲），必须在拷贝到托管张量后立刻 Dispose，
                //    不能拖到分割后处理结束——proto 解码很慢，会把本轮显存一直钉住。
                List<DenseTensor<float>> convertedOutputs;
                var inferenceStart = System.Diagnostics.Stopwatch.StartNew();
                using (var runOutputs = _session.Run(inputValues))
                {
                    InferenceMs += inferenceStart.Elapsed.TotalMilliseconds;

                    var copyStart = System.Diagnostics.Stopwatch.StartNew();
                    convertedOutputs = ToFloatTensors(runOutputs);
                    PostprocessMs += copyStart.Elapsed.TotalMilliseconds;
                }
                // session.Run 无法中途打断；推理结束后立即检测超时令牌
                ct.ThrowIfCancellationRequested();

                // 3. 后处理：托管 float 张量逐图解析（子类实现，batchIndex 定位各图结果）；
                //    原始输入图一并传入，供派生灰度统计等需访问原图像素的解析步骤使用
                //    （输入图在 PreProcess 中不被修改，后处理阶段直接读取安全）
                var postprocessStart = System.Diagnostics.Stopwatch.StartNew();
                try
                {
                    for (int i = 0; i < inputMats.Count; i++)
                        allResults.Add(PostProcess(convertedOutputs, lbParamsList[i], i, inputMats[i]));
                    // 后处理结束后再检测一次，避免超时后仍返回成功结果
                    ct.ThrowIfCancellationRequested();
                    return allResults;
                }
                finally
                {
                    PostprocessMs += postprocessStart.Elapsed.TotalMilliseconds;
                }
            }
            finally
            {
                System.Runtime.GCSettings.LatencyMode = oldGCLatency;
            }
        }
    }
}
