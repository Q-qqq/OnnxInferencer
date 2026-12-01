namespace OnnxEngine
{
    /// <summary>
    /// 执行设备枚举
    /// </summary>
    public enum Driver
    {
        /// <summary>CPU 推理</summary>
        CPU = 0,
        /// <summary>CUDA GPU 推理</summary>
        CUDA = 1
    }

    /// <summary>
    /// 分类推理预处理类型。数值归一化两种都是 BGR→RGB 后除以 255（mean=0、std=1）。
    /// </summary>
    public enum ClassifyPreprocessType
    {
        /// <summary>
        /// Ultralytics 分类默认：正方形输入把短边缩放到目标边长后中心裁剪；
        /// 非正方形输入直接缩放到目标宽高。长边超出部分被裁掉。
        /// </summary>
        CenterCrop = 0,

        /// <summary>
        /// OpenLY <c>ClassifyLetterBox</c>（auto=false）：等比缩放到能放进目标尺寸，
        /// 不足部分用 114 灰边居中填充，保留整张图像。
        /// </summary>
        LetterBox = 1
    }

    /// <summary>
    /// 模型输入布局模式。
    /// </summary>
    public enum InputMode
    {
        /// <summary>NCHW 布局：[N, C, H, W]（默认值，Ultralytics 动态导出标准布局）</summary>
        NCHW = 0,

        /// <summary>NHWC 布局：[N, H, W, C]</summary>
        NHWC = 1
    }
}
