namespace OnnxEngine
{
    /// <summary>
    /// 带边界框的检测结果：位置尺寸与 ROI 灰度统计。
    /// </summary>
    public class BboxDetection : Detection
    {
        /// <summary>边界框左上角 X</summary>
        public float X { get; set; }

        /// <summary>边界框左上角 Y</summary>
        public float Y { get; set; }

        /// <summary>边界框宽度</summary>
        public float Width { get; set; }

        /// <summary>边界框高度</summary>
        public float Height { get; set; }

        /// <summary>面积（像素，bbox 路径 = 宽×高；分割路径由 YoloOnnxSegmentInferencer 覆盖为轮廓面积）</summary>
        public double Area { get; set; }

        /// <summary>对比度（外扩矩形内目标与周围环境平均灰度之差的绝对值：bbox 路径目标 = bbox、环境 = 外扩环带；分割路径由 YoloOnnxSegmentInferencer 覆盖为轮廓内/外）</summary>
        public double Contrast { get; set; }

        /// <summary>平均灰度值（bbox 路径 = bbox 内均值；分割路径由 YoloOnnxSegmentInferencer 覆盖为轮廓内均值）</summary>
        public double AvgGrayValue { get; set; }

        /// <summary>
        /// 模型特定的附加原始列数据（seg 掩码系数 / end2end 掩码点 / 后续 pose 关键点等），
        /// 由基类解析时暂存、随 NMS 过滤、子类 ConstructResult/ConstructResults 消费。
        /// 引擎内部传递用（internal），不属于公共结果契约。
        /// </summary>
        internal float[] RawExtraData { get; set; }
    }
}
