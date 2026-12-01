using System;

namespace OnnxEngine
{
    /// <summary>
    /// 单条线段，坐标为调用方给出的偏移之后的原图坐标。
    /// </summary>
    [Serializable]
    public sealed class DeepLsdLine
    {
        /// <summary>结果序号，从 0 开始。</summary>
        public int LineId { get; set; }

        /// <summary>起点 X。</summary>
        public double X1 { get; set; }

        /// <summary>起点 Y。</summary>
        public double Y1 { get; set; }

        /// <summary>终点 X。</summary>
        public double X2 { get; set; }

        /// <summary>终点 Y。</summary>
        public double Y2 { get; set; }

        /// <summary>LSD 矩形宽度（像素）。</summary>
        public double Width { get; set; }

        /// <summary>角度精度 (0,1)，来自 LSD。</summary>
        public double Precision { get; set; }

        /// <summary>-log10(NFA)，越大越可靠。</summary>
        public double NegLogNfa { get; set; }

        /// <summary>方向分组编号，未分组时为 -1。</summary>
        public int GroupId { get; set; } = -1;

        /// <summary>
        /// 沿区域箭头方向的位置序号（1 起）。筛选后按中点投影排序时写入，
        /// 供结果表显示“这是箭头方向的第几条线”。
        /// </summary>
        public int PositionIndex { get; set; }

        /// <summary>与线样板的共线度（0–1，1 = 完全共线）。未启用线样板时为 0。</summary>
        public double TemplateCollinearity { get; set; }

        /// <summary>
        /// 沿线采样的平均灰度梯度幅值（与灰度阈值同量纲）。
        /// 未采样到有效梯度时为 0。
        /// </summary>
        public double GrayGradient { get; set; }

        /// <summary>线段长度（像素）。</summary>
        public double Length
        {
            get
            {
                double dx = X2 - X1;
                double dy = Y2 - Y1;
                return Math.Sqrt(dx * dx + dy * dy);
            }
        }

        /// <summary>线段角度（度），范围 [0,180)。</summary>
        public double AngleDeg
        {
            get
            {
                double a = Math.Atan2(Y2 - Y1, X2 - X1) * 180.0 / Math.PI;
                a %= 180.0;
                if (a < 0) a += 180.0;
                return a;
            }
        }

        /// <summary>中点 X。</summary>
        public double MidX
        {
            get { return (X1 + X2) * 0.5; }
        }

        /// <summary>中点 Y。</summary>
        public double MidY
        {
            get { return (Y1 + Y2) * 0.5; }
        }
    }
}
