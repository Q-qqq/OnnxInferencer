namespace OnnxEngine
{
    /// <summary>
    /// DeepLSD 线场推理结果。
    /// DistanceField 与 LineLevel 均为模型输出分辨率下的行优先数组。
    /// </summary>
    public sealed class DeepLsdFieldMap
    {
        /// <summary>场图宽度。</summary>
        public int Width { get; set; }

        /// <summary>场图高度。</summary>
        public int Height { get; set; }

        /// <summary>线距离场 df，值越小越靠近线段中心。</summary>
        public float[] DistanceField { get; set; }

        /// <summary>线方向场 line_level，范围约 [0, π]。</summary>
        public float[] LineLevel { get; set; }
    }
}
