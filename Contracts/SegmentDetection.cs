using System.Collections.Generic;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// 单个实例分割检测结果。
    /// 继承 <see cref="BboxDetection"/>（位置尺寸 + ROI 灰度统计）与 <see cref="Detection"/>（类别 + 置信度）。
    /// </summary>
    public class SegmentDetection : BboxDetection
    {
        /// <summary>分割轮廓点（像素坐标）</summary>
        public List<Point2f> MaskContour { get; set; }

        // === 引擎中计算的轮廓特征（原图像素单位） ===

        /// <summary>外接矩形宽度（像素，轴对齐 x 方向跨度）</summary>
        public double BoundingRectWidth { get; set; }

        /// <summary>外接矩形高度（像素，轴对齐 y 方向跨度）</summary>
        public double BoundingRectHeight { get; set; }

        /// <summary>最小外接矩形长边（像素，长边/短边取 RotatedRect 两边的 Max/Min）</summary>
        public double MinAreaRectLength { get; set; }

        /// <summary>最小外接矩形短边（像素）</summary>
        public double MinAreaRectWidth { get; set; }

        /// <summary>中心线长度/弧长（像素，周长/2 − 距离变换线宽；End2End 模型无掩码栅格时为 0）</summary>
        public double SkeletonLength { get; set; }

        // === 引擎中计算的派生指标（ConstructResult 收尾；分割目标必须有轮廓，无有效轮廓直接报错） ===

        /// <summary>周长（像素）</summary>
        public double PerimeterPixels { get; set; }
    }

}
