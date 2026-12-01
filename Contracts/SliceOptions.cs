namespace OnnxEngine
{
    /// <summary>
    /// 切片推理参数（对齐 OpenLY SAHI 在线切片）。
    /// 传给 <c>Run(..., SliceOptions)</c> 时整套优先于模型 metadata；
    /// 未传入且模型 <c>slice=true</c> 时由引擎从 metadata 构造；两边都没有则不切片。
    /// </summary>
    public class SliceOptions
    {
        /// <summary>切片宽度（像素）。&lt;=0 时用 max(256, imgsz)。</summary>
        public int SliceWidth { get; set; }

        /// <summary>切片高度（像素）。&lt;=0 时用 max(256, imgsz)。</summary>
        public int SliceHeight { get; set; }

        /// <summary>水平重叠比例，钳到 [0, 0.99)。</summary>
        public float OverlapWidthRatio { get; set; } = 0.25f;

        /// <summary>垂直重叠比例，钳到 [0, 0.99)。</summary>
        public float OverlapHeightRatio { get; set; } = 0.25f;

        /// <summary>
        /// 切片阶段分数阈值（合并前）。检测/分割实际使用
        /// min(本值, 调用方 scoreThreshold)；缺省 0.01。
        /// </summary>
        public float SliceScoreThreshold { get; set; } = 0.01f;

        /// <summary>Greedy-NMM 匹配度量：IOS（默认）或 IOU。</summary>
        public string MatchMetric { get; set; } = "IOS";

        /// <summary>Greedy-NMM 匹配阈值，缺省 0.5。</summary>
        public float MatchThreshold { get; set; } = 0.5f;
    }
}
