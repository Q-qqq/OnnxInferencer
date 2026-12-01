using System;
using System.Runtime.InteropServices;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// 将 DeepLSD 输出的 df / line_level 场转换为 LSD 所需的梯度幅值与梯度角度场。
    /// 算法口径对齐 deeplsd.py 的 detect_afm_lines。
    /// </summary>
    internal static class FieldMapBuilder
    {
        /// <summary>LSD 中表示"该像素梯度方向未定义"的哨兵值。</summary>
        public const float NotDefinedAngle = -1024.0f;

        private const int AngleBins = 4096;
        private static readonly double[] SinTable;
        private static readonly double[] CosTable;

        static FieldMapBuilder()
        {
            SinTable = new double[AngleBins + 1];
            CosTable = new double[AngleBins + 1];
            for (int i = 0; i <= AngleBins; i++)
            {
                double angle = Math.PI * i / AngleBins;
                SinTable[i] = Math.Sin(angle);
                CosTable[i] = Math.Cos(angle);
            }
        }

        /// <summary>
        /// 生成梯度场：幅度场（5 − df）+ 方向场（line_level 与图像梯度对齐后的有符号方向）。
        /// 图像梯度只保留 gx/gy 分量，灰度与极性在共线合并后按线段采样时再算，
        /// 避免整幅图的 Atan2 和幅值数组。
        /// </summary>
        /// <param name="gray">原始灰度图（ROI 区域），CV_8UC1。</param>
        /// <param name="fieldMap">模型输出的线场（模型分辨率）。</param>
        /// <param name="options">提线参数，含线场阈值。</param>
        /// <param name="gradientNorm">输出梯度幅值场，行优先，长度 = 宽 × 高。</param>
        /// <param name="gradientAngle">输出梯度角度场（弧度），行优先。</param>
        /// <param name="resizedDistanceField">缩放到当前检测尺寸的距离场。</param>
        /// <param name="resizedLineLevel">缩放到当前检测尺寸的线方向场。</param>
        /// <param name="gradientX">图像梯度 X 分量，供线段级灰度/极性采样。</param>
        /// <param name="gradientY">图像梯度 Y 分量，供线段级灰度/极性采样。</param>
        public static void Build(
            Mat gray,
            DeepLsdFieldMap fieldMap,
            DeepLsdLineOptions options,
            out float[] gradientNorm,
            out float[] gradientAngle,
            out float[] resizedDistanceField,
            out float[] resizedLineLevel,
            out float[] gradientX,
            out float[] gradientY)
        {
            if (gray == null || gray.Empty())
                throw new ArgumentException("灰度图为空", nameof(gray));
            if (fieldMap == null || fieldMap.DistanceField == null || fieldMap.LineLevel == null)
                throw new ArgumentException("线场为空", nameof(fieldMap));
            if (options == null)
                options = new DeepLsdLineOptions();

            gradientNorm = null;
            gradientAngle = null;
            resizedDistanceField = null;
            resizedLineLevel = null;
            gradientX = null;
            gradientY = null;

            int width = gray.Width;
            int height = gray.Height;
            int count = width * height;
            double gradientThreshold = options.GradientThreshold;

            using (var dfMat = Mat.FromPixelData(fieldMap.Height, fieldMap.Width, MatType.CV_32FC1, fieldMap.DistanceField))
            using (var llMat = Mat.FromPixelData(fieldMap.Height, fieldMap.Width, MatType.CV_32FC1, fieldMap.LineLevel))
            using (var dfResized = new Mat())
            using (var llResized = new Mat())
            {
                if (fieldMap.Width == width && fieldMap.Height == height)
                {
                    dfMat.CopyTo(dfResized);
                    llMat.CopyTo(llResized);
                }
                else
                {
                    Cv2.Resize(dfMat, dfResized, new Size(width, height), 0, 0, InterpolationFlags.Linear);
                    Cv2.Resize(llMat, llResized, new Size(width, height), 0, 0, InterpolationFlags.Linear);
                }

                var df = new float[count];
                var ll = new float[count];
                CopyContinuous(dfResized, df);
                CopyContinuous(llResized, ll);
                resizedDistanceField = df;
                resizedLineLevel = ll;

                ComputeImageGradient(gray, out gradientX, out gradientY);

                gradientNorm = new float[count];
                gradientAngle = new float[count];
                const double inverseBin = AngleBins / Math.PI;

                for (int i = 0; i < count; i++)
                {
                    float norm = 5.0f - df[i];
                    if (norm < 0f) norm = 0f;
                    gradientNorm[i] = norm;

                    double lineAngle = ll[i];
                    int bin = (int)Math.Round(lineAngle * inverseBin);
                    if (bin < 0)
                        bin = 0;
                    else if (bin > AngleBins)
                        bin = AngleBins;

                    // 用 gx/gy 与 line_level 的切向做点积判断符号，避免逐像素 Atan2。
                    double dot = gradientX[i] * SinTable[bin] - gradientY[i] * CosTable[bin];
                    double aligned = dot >= 0 ? lineAngle - Math.PI : lineAngle;
                    aligned = Mod(aligned, 2.0 * Math.PI);

                    // 灰度阈值与极性只在共线合并后按整条线段过滤，这里不做像素级排除。
                    if (norm < gradientThreshold)
                        aligned = NotDefinedAngle;

                    gradientAngle[i] = (float)aligned;
                }

                // 官方实现对第一行与第一列做屏蔽，避免边界差分带来的伪梯度。
                for (int x = 0; x < width; x++)
                {
                    gradientAngle[x] = NotDefinedAngle;
                    gradientNorm[x] = 0f;
                }
                for (int y = 0; y < height; y++)
                {
                    int index = y * width;
                    gradientAngle[index] = NotDefinedAngle;
                    gradientNorm[index] = 0f;
                }
            }
        }

        /// <summary>
        /// 高斯模糊后计算 gx/gy 两个分量。不再计算整幅图的幅值和 Atan2，
        /// 线段级灰度/极性检查在采样点按分量现算。
        /// </summary>
        private static void ComputeImageGradient(Mat gray, out float[] gradientX, out float[] gradientY)
        {
            using (var grayF = new Mat())
            using (var blurred = new Mat())
            {
                if (gray.Depth() == MatType.CV_32F)
                    gray.CopyTo(grayF);
                else
                    gray.ConvertTo(grayF, MatType.CV_32FC1);

                Cv2.GaussianBlur(grayF, blurred, new Size(7, 7), 1.0);

                int width = gray.Width;
                int height = gray.Height;
                int count = width * height;

                var pixels = new float[count];
                CopyContinuous(blurred, pixels);

                gradientX = new float[count];
                gradientY = new float[count];

                // 相邻像素差分（不再乘 0.5）：幅值量纲接近灰度差 0–255，
                // 与界面「灰度阈值」语义一致；方向符号不变，极性判断不受影响。
                for (int y = 0; y < height; y++)
                {
                    int row = y * width;
                    for (int x = 1; x < width; x++)
                        gradientX[row + x] = pixels[row + x] - pixels[row + x - 1];
                }
                for (int y = 1; y < height; y++)
                {
                    int row = y * width;
                    int previousRow = row - width;
                    for (int x = 0; x < width; x++)
                        gradientY[row + x] = pixels[row + x] - pixels[previousRow + x];
                }
            }
        }

        /// <summary>
        /// 按行拷贝连续或带对齐填充的单通道 float 图，避免把行距当成紧凑数组长度。
        /// </summary>
        private static void CopyContinuous(Mat source, float[] destination)
        {
            int width = source.Width;
            int height = source.Height;
            long step = source.Step();
            for (int y = 0; y < height; y++)
            {
                IntPtr row = new IntPtr(source.Data.ToInt64() + y * step);
                Marshal.Copy(row, destination, y * width, width);
            }
        }

        private static double Mod(double value, double modulus)
        {
            double result = value % modulus;
            if (result < 0)
                result += modulus;
            return result;
        }
    }
}