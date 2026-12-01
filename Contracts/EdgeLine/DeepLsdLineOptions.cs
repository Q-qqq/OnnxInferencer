namespace OnnxEngine
{
    /// <summary>
    /// 传给 <see cref="DeepLsdFieldInferencer.DetectLines"/> 的提线参数。
    /// </summary>
    public sealed class DeepLsdLineOptions
    {
        /// <summary>线场梯度幅值阈值（5 − df），低于该值的像素不参与提线。</summary>
        public double GradientThreshold { get; set; } = 3.0;

        /// <summary>灰度图梯度幅值阈值。大于 0 时，在共线合并后按整条线段的平均灰度梯度过滤；0 = 不启用。</summary>
        public double GrayGradientThreshold { get; set; }

        /// <summary>边缘极性。非任意时，在共线合并后按线段方向与极性场的一致性筛选。</summary>
        public EdgePolarity Polarity { get; set; }

        /// <summary>搜索方向 X，像素空间。与卡尺区域 X 轴相同，从暗到明沿此方向看灰度升高。</summary>
        public double SearchDirX { get; set; } = 1.0;

        /// <summary>搜索方向 Y，像素空间。</summary>
        public double SearchDirY { get; set; }

        /// <summary>最终线段的最小长度（像素）。在端点细化和共线合并之后判断。</summary>
        public double MinLineLength { get; set; } = 10.0;

        /// <summary>最终线段角度范围下限（度，0–180）。min&gt;max 表示跨越 0°/180° 的环绕区间。</summary>
        public double MinAngleDeg { get; set; }

        /// <summary>最终线段角度范围上限（度，0–180）。与下限写反时按环绕区间解释，不再对调。</summary>
        public double MaxAngleDeg { get; set; } = 180.0;

        /// <summary>最大线段数量。</summary>
        public int MaxLineCount { get; set; } = 500;

        /// <summary>
        /// 沿搜索方向（区域 X 轴）从 1 开始的起始序号；筛选后从该条开始取线。
        /// </summary>
        public int PositionIndex { get; set; } = 1;

        /// <summary>搜索方向起点 X（区域原点，像素空间）。</summary>
        public double SearchOriginX { get; set; }

        /// <summary>搜索方向起点 Y（区域原点，像素空间）。</summary>
        public double SearchOriginY { get; set; }

        /// <summary>是否启用线样板筛选。启用后按共线度排序，最佳者为主结果，起始序号不生效。</summary>
        public bool UseLineTemplate { get; set; }

        /// <summary>线样板起点 X（当前检测坐标）。</summary>
        public double TemplateX1 { get; set; }

        /// <summary>线样板起点 Y（当前检测坐标）。</summary>
        public double TemplateY1 { get; set; }

        /// <summary>线样板终点 X（当前检测坐标）。</summary>
        public double TemplateX2 { get; set; }

        /// <summary>线样板终点 Y（当前检测坐标）。</summary>
        public double TemplateY2 { get; set; }

        /// <summary>最小共线度（0–1）。0 = 只取最佳，不做阈值剔除。</summary>
        public double TemplateMinCollinearity { get; set; }

        /// <summary>线样板角度容差（度，无向 0–90）。0 = 不按角度剔除。</summary>
        public double TemplateAngleToleranceDeg { get; set; } = 5.0;

        /// <summary>线样板法向容差（当前检测像素）：垂距硬上限，同时用作共线度的衰减尺度。</summary>
        public double TemplateDistanceTolerancePx { get; set; } = 5.0;

        /// <summary>NFA 阈值（-log10(NFA)），低于该值的线段丢弃。</summary>
        public double NfaThreshold { get; set; }

        /// <summary>
        /// HAWP 分数阈值（0–1）。仅 HAWP 路径使用。
        /// 0 = 不按分数剔除；大于 0 时低于该值的候选线丢弃。
        /// 图内已筛掉极低分，此阈值只能再滤、不能放宽图内下限。
        /// </summary>
        public double ScoreThreshold { get; set; }

        /// <summary>是否做共线线段合并。</summary>
        public bool MergeCollinear { get; set; } = true;

        /// <summary>共线合并的角度容差（度）。</summary>
        public double MergeAngleToleranceDeg { get; set; } = 3.0;

        /// <summary>共线合并的法向容差（像素）：两条线段到同一直线的最大垂直距离。</summary>
        public double MergeNormalTolerancePx { get; set; } = 2.0;

        /// <summary>共线合并允许的沿线端点间隙（像素）。</summary>
        public double MergeGapPx { get; set; } = 8.0;

        /// <summary>是否基于距离场做端点细化。</summary>
        public bool RefineEndpoints { get; set; } = true;

        /// <summary>端点细化搜索半径（像素）。</summary>
        public int RefineRadius { get; set; } = 3;

        /// <summary>是否按灭点方向分组。</summary>
        public bool GroupByVanishingPoint { get; set; }

        /// <summary>灭点分组的内点残差容差（像素）。</summary>
        public double VanishingPointTolerancePx { get; set; } = 2.0;

        /// <summary>当前图像相对原图的 X 偏移，返回的线段会加回原图坐标。</summary>
        public int OffsetX { get; set; }

        /// <summary>当前图像相对原图的 Y 偏移。</summary>
        public int OffsetY { get; set; }

        /// <summary>
        /// 实际检测区域多边形（原图坐标，按 x0,y0,x1,y1… 排列）。
        /// 非空时只保留中点落在该多边形内的线段；为空表示只按检测窗口外接矩形筛选。
        /// </summary>
        public double[] RegionPolygon { get; set; }

        /// <summary>
        /// 裁图局部坐标到原图的 2×3 仿射矩阵，按 m00,m01,m02,m10,m11,m12 排列。
        /// 用于把裁图内的线段角度换算回原图角度做角度范围过滤；为空时角度按裁图坐标判断。
        /// </summary>
        public double[] CropToImage { get; set; }
    }
}
