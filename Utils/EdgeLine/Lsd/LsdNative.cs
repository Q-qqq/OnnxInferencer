using System;
using System.Runtime.InteropServices;

namespace OnnxEngine
{
    /// <summary>
    /// 与 lsd_wrapper.h 中 LSD_Line 一一对应的托管结构体。
    /// 字段顺序与数量不可调整。
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct LsdLineNative
    {
        public double X1;
        public double Y1;
        public double X2;
        public double Y2;
        public double Width;
        public double P;
        public double NegLogNfa;
    }

    /// <summary>
    /// lsd_deeplsd.dll 的 P/Invoke 封装。
    /// 注意：原生实现内部出错会直接终止进程，所有入参必须在调用前校验。
    /// </summary>
    internal static class LsdNative
    {
        private const string DllName = "lsd_deeplsd.dll";

        /// <summary>
        /// float 入参版本，内部转 double。
        /// </summary>
        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int lsd_detect_float(
            [In] float[] img,
            [In] float[] gradnorm,
            [In] float[] gradangle,
            int h,
            int w,
            float scale,
            float densityTh,
            int gradNfa,
            [Out] LsdLineNative[] outLines,
            int maxLineCnt);

        /// <summary>
        /// double 入参版本，使用 LSD 原生精度。
        /// </summary>
        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int lsd_detect_double(
            [In] double[] img,
            [In] double[] gradnorm,
            [In] double[] gradangle,
            int h,
            int w,
            double scale,
            double densityTh,
            int gradNfa,
            [Out] LsdLineNative[] outLines,
            int maxLineCnt);

        /// <summary>
        /// 安全调用 LSD 提线。
        /// </summary>
        /// <param name="image">灰度图，行优先，取值范围 0~255。</param>
        /// <param name="gradNorm">梯度幅值场，行优先。</param>
        /// <param name="gradAngle">梯度角度场（弧度），未定义像素应为 -1024。</param>
        /// <param name="width">图像宽度。</param>
        /// <param name="height">图像高度。</param>
        /// <param name="maxLines">线段缓冲区容量。</param>
        /// <param name="lines">输出线段数组（长度为实际检出数量）。</param>
        /// <returns>错误消息；成功时返回 null。</returns>
        public static string TryDetect(
            float[] image,
            float[] gradNorm,
            float[] gradAngle,
            int width,
            int height,
            int maxLines,
            out LsdLineNative[] lines)
        {
            lines = null;

            if (width <= 0 || height <= 0)
                return "图像尺寸非法";
            if (maxLines <= 0)
                return "线段缓冲区容量必须大于 0";

            int expected = width * height;
            if (image == null || image.Length != expected)
                return "灰度图像长度与尺寸不匹配";
            if (gradNorm == null || gradNorm.Length != expected)
                return "梯度幅值场长度与尺寸不匹配";
            if (gradAngle == null || gradAngle.Length != expected)
                return "梯度角度场长度与尺寸不匹配";

            var buffer = new LsdLineNative[maxLines];
            int count;
            try
            {
                count = lsd_detect_float(
                    image, gradNorm, gradAngle,
                    height, width,
                    1.0f, 0.0f, 1,
                    buffer, maxLines);
            }
            catch (Exception ex)
            {
                return "调用 LSD 原生库失败: " + ex.Message;
            }

            if (count <= 0)
            {
                lines = new LsdLineNative[0];
                return null;
            }

            if (count > maxLines)
                count = maxLines;

            lines = new LsdLineNative[count];
            Array.Copy(buffer, lines, count);
            return null;
        }
    }
}