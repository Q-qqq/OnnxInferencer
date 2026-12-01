namespace OnnxEngine
{
    /// <summary>
    /// LetterBox 预处理返回的几何参数，用于后续坐标映射。
    /// </summary>
    public class LetterBoxParams
    {
        /// <summary>原始图像尺寸 (height, width)</summary>
        public (int Height, int Width) OrigShape { get; set; }

        /// <summary>目标尺寸 (height, width)</summary>
        public (int Height, int Width) NewShape { get; set; }

        /// <summary>缩放比例 (width, height)</summary>
        public (double Width, double Height) Ratio { get; set; }

        /// <summary>缩放后未填充的尺寸 (width, height)</summary>
        public (int Width, int Height) NewUnpad { get; set; }

        /// <summary>上边距 (px)</summary>
        public int Top { get; set; }

        /// <summary>下边距 (px)</summary>
        public int Bottom { get; set; }

        /// <summary>左边距 (px)</summary>
        public int Left { get; set; }

        /// <summary>右边距 (px)</summary>
        public int Right { get; set; }
    }
}
