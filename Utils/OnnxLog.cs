using System;

namespace OnnxEngine
{
    /// <summary>
    /// ONNX 引擎日志级别。
    /// </summary>
    public enum OnnxLogLevel
    {
        /// <summary>关键流程信息（模型加载、预热耗时、执行设备选择等）</summary>
        Info,

        /// <summary>可恢复的异常或回退提示（CUDA 回退 CPU、预热失败等）</summary>
        Warn,

        /// <summary>加载失败等错误</summary>
        Error
    }

    /// <summary>
    /// ONNX 推理引擎的日志输出点。
    /// 引擎本身不依赖任何日志框架：由调用方设置 <see cref="Sink"/> 决定日志去向
    /// （如转接到 SystemLogger、Trace 或界面日志）；未设置时静默丢弃。
    /// </summary>
    public static class OnnxLog
    {
        /// <summary>
        /// 日志回调：(级别, 消息, 异常)。异常可能为 null。
        /// 由宿主在启动阶段设置，引擎内部只读取。
        /// </summary>
        public static Action<OnnxLogLevel, string, Exception> Sink { get; set; }

        internal static void Info(string message)
            => Sink?.Invoke(OnnxLogLevel.Info, message, null);

        internal static void Warn(string message, Exception exception = null)
            => Sink?.Invoke(OnnxLogLevel.Warn, message, exception);

        internal static void Error(string message, Exception exception = null)
            => Sink?.Invoke(OnnxLogLevel.Error, message, exception);
    }
}
