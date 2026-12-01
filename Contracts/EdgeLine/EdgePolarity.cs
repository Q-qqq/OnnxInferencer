namespace OnnxEngine
{
    /// <summary>
    /// 越过边缘时的灰度变化方向，沿搜索框 X 轴判定，口径与卡尺相同。
    /// </summary>
    public enum EdgePolarity
    {
        /// <summary>不按极性筛选。</summary>
        Any = 0,

        /// <summary>沿搜索方向灰度升高（暗到明）。</summary>
        DarkToLight = 1,

        /// <summary>沿搜索方向灰度降低（明到暗）。</summary>
        LightToDark = 2
    }
}
