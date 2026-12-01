using System;
using System.Collections.Generic;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// AI 通用工具类。
    /// 提供 LetterBox 图像预处理、Mat→Tensor 转换等 AI 推理相关的通用方法。
    /// </summary>
    public static class AIUtils
    {
        /// <summary>
        /// YOLO LetterBox：等比缩放 + 自适应填充，使图像达到推理输入尺寸。
        /// 原地修改源 Mat。返回的 <see cref="LetterBoxParams"/> 可用于坐标映射（ratio, padding 等）。
        ///
        /// 对应 Ultralytics YOLO LetterBox 实现。
        /// </summary>
        /// <param name="src">源图像（原地修改）</param>
        /// <param name="targetWidth">目标宽度</param>
        /// <param name="targetHeight">目标高度</param>
        /// <param name="auto">最小矩形模式：padding 对齐到 stride 倍数（模型 stride=32 时有效）</param>
        /// <param name="scaleFill">拉伸填充模式：直接拉伸到目标尺寸，不做 padding</param>
        /// <param name="scaleUp">是否允许放大。false 时只缩小不放大（val 场景提 mAP）</param>
        /// <param name="center">是否居中。false 时图像对齐左上角</param>
        /// <param name="stride">模型步长（auto 模式时使用，默认 32）</param>
        /// <param name="paddingValue">填充灰度值，默认 114</param>
        /// <param name="interpolation">缩放插值方式，默认 Linear</param>
        /// <returns>LetterBox 几何参数</returns>
        public static LetterBoxParams LetterBox(
            Mat src,
            int targetWidth,
            int targetHeight,
            bool auto = false,
            bool scaleFill = false,
            bool scaleUp = true,
            bool center = false,
            int stride = 32,
            int paddingValue = 114,
            InterpolationFlags interpolation = InterpolationFlags.Linear)
        {
            int imh = src.Height, imw = src.Width;
            int newH = targetHeight, newW = targetWidth;

            // 1. 计算缩放比例
            double r = Math.Min((double)newH / imh, (double)newW / imw);
            if (!scaleUp)
                r = Math.Min(r, 1.0);

            double ratioW = r, ratioH = r;

            // 2. 未填充的缩放尺寸
            int newUnpadW = (int)Math.Round(imw * r);
            int newUnpadH = (int)Math.Round(imh * r);

            // 3. 计算 padding
            double dw = newW - newUnpadW;
            double dh = newH - newUnpadH;

            if (auto)
            {
                // 最小矩形：padding 只补齐到 stride 倍数
                dw %= stride;
                dh %= stride;
            }
            else if (scaleFill)
            {
                // 拉伸填充
                dw = 0;
                dh = 0;
                newUnpadW = newW;
                newUnpadH = newH;
                ratioW = (double)newW / imw;
                ratioH = (double)newH / imh;
            }

            int top, bottom, left, right;
            if (center)
            {
                dw /= 2.0;
                dh /= 2.0;
                top = (int)Math.Round(dh - 0.1);
                bottom = (int)Math.Round(dh + 0.1);
                left = (int)Math.Round(dw - 0.1);
                right = (int)Math.Round(dw + 0.1);
            }
            else
            {
                top = 0;
                bottom = (int)Math.Round(dh + 0.1);
                left = 0;
                right = (int)Math.Round(dw + 0.1);
            }

            // 4. 缩放图像
            if (imw != newUnpadW || imh != newUnpadH)
                Cv2.Resize(src, src, new Size(newUnpadW, newUnpadH), 0, 0, interpolation);

            // 5. 填充边界
            Cv2.CopyMakeBorder(src, src, top, bottom, left, right,
                BorderTypes.Constant, new Scalar(paddingValue, paddingValue, paddingValue));

            return new LetterBoxParams
            {
                OrigShape = (imh, imw),
                NewShape = (newH, newW),
                Ratio = (ratioW, ratioH),
                NewUnpad = (newUnpadW, newUnpadH),
                Top = top,
                Bottom = bottom,
                Left = left,
                Right = right
            };
        }

        /// <summary>
        /// 将 LetterBox 预处理后的 Mat 转换为 ONNX 输入 DenseTensor（float，归一化到 [0, 1]）。
        /// 调用方需确保 mat 已是目标尺寸（通过 LetterBox 预处理），且为 BGR 三通道。
        /// </summary>
        /// <param name="mat">已 LetterBox 处理的三通道 BGR Mat</param>
        /// <param name="isNHWC">true: NHWC [N,H,W,C] 布局；false: NCHW [N,C,H,W] 布局</param>
        /// <returns>DenseTensor{float}，归一化到 [0, 1]，BGR→RGB 通道顺序</returns>
        public static DenseTensor<float> MatToTensor(Mat mat, bool isNHWC)
        {
            int height = mat.Height;
            int width = mat.Width;
            int channels = mat.Channels();

            DenseTensor<float> inputTensor;
            var tensorSpan = default(Span<float>);

            if (isNHWC)
            {
                // NHWC：[N, H, W, C]
                inputTensor = new DenseTensor<float>(new[] { 1, height, width, channels });
                tensorSpan = inputTensor.Buffer.Span;
                int rowStride = width * channels;

                for (int y = 0; y < height; y++)
                {
                    IntPtr ptr = mat.Ptr(y);
                    unsafe
                    {
                        byte* pdata = (byte*)(void*)ptr;
                        for (int x = 0; x < width; x++)
                        {
                            int offset = x * 3;
                            int pixelBase = y * rowStride + x * channels;
                            // NHWC：逐像素连续存放 [R, G, B]，OpenCV BGR → ONNX RGB
                            tensorSpan[pixelBase + 0] = pdata[offset + 2] / 255f; // R
                            tensorSpan[pixelBase + 1] = pdata[offset + 1] / 255f; // G
                            tensorSpan[pixelBase + 2] = pdata[offset] / 255f;     // B
                        }
                    }
                }
            }
            else
            {
                // NCHW：[N, C, H, W]
                inputTensor = new DenseTensor<float>(new[] { 1, channels, height, width });
                tensorSpan = inputTensor.Buffer.Span;
                int planeSize = height * width;

                for (int y = 0; y < height; y++)
                {
                    IntPtr ptr = mat.Ptr(y);
                    unsafe
                    {
                        byte* pdata = (byte*)(void*)ptr;
                        for (int x = 0; x < width; x++)
                        {
                            int offset = x * 3;
                            int pixelIdx = y * width + x;
                            // CHW：[C][H][W] = channel * planeSize + y * width + x
                            // OpenCV BGR → ONNX RGB
                            tensorSpan[0 * planeSize + pixelIdx] = pdata[offset + 2] / 255f; // R
                            tensorSpan[1 * planeSize + pixelIdx] = pdata[offset + 1] / 255f; // G
                            tensorSpan[2 * planeSize + pixelIdx] = pdata[offset] / 255f;     // B
                        }
                    }
                }
            }

            return inputTensor;
        }

        // ====================================================================
        // Non-Maximum Suppression（Ultralytics YOLO 风格）
        // ====================================================================
        // 提供两层 API：
        //   1. 底层数组接口 → 返回保留索引，任何检测类型可用
        //   2. 上层 SegmentDetection 重载 → 便捷包装
        //
        // 核心算法使用 max_wh offset trick：
        //   非 agnostic 模式下，每个框的坐标偏移 maxWh * classId，
        //   不同类别在坐标空间中相距 ≥7680，IoU 恒为 0，
        //   单次 NMS 即可完成所有类别的类别内抑制（等效 torchvision.ops.nms）。
        // ====================================================================

        /// <summary>
        /// 底层 NMS：对 axis-aligned 框数组执行 Ultralytics 风格的非极大值抑制，
        /// 返回保留的索引列表。调用方可按索引筛选任意类型的检测结果。
        /// </summary>
        /// <param name="x1">左上角 X 坐标数组</param>
        /// <param name="y1">左上角 Y 坐标数组</param>
        /// <param name="x2">右下角 X 坐标数组</param>
        /// <param name="y2">右下角 Y 坐标数组</param>
        /// <param name="scores">置信度分数数组</param>
        /// <param name="classIds">类别 ID 数组（可为 null，视为全部同类）</param>
        /// <param name="iouThreshold">IoU 抑制阈值（超过则抑制）</param>
        /// <param name="agnostic">类别无关模式。false 时同类抑制，true 时跨类抑制</param>
        /// <param name="maxDet">最多保留检测数</param>
        /// <param name="maxNms">参与 NMS 的最大框数（按分数取前 K）</param>
        /// <param name="maxWh">类别分离偏移常量（默认 7680，匹配 Ultralytics）</param>
        /// <returns>保留的索引列表</returns>
        public static List<int> NonMaxSuppression(
            IReadOnlyList<float> x1, IReadOnlyList<float> y1,
            IReadOnlyList<float> x2, IReadOnlyList<float> y2,
            IReadOnlyList<float> scores,
            IReadOnlyList<int> classIds,
            float iouThreshold,
            bool agnostic = false,
            int maxDet = 300,
            int maxNms = 30000,
            int maxWh = 7680)
        {
            int count = x1.Count;
            if (count == 0) return new List<int>();

            // 1. 按分数降序排列索引
            var order = new int[count];
            for (int i = 0; i < count; i++) order[i] = i;
            Array.Sort(order, (a, b) => scores[b].CompareTo(scores[a]));

            // 2. 截断到 maxNms
            int n = count <= maxNms ? count : maxNms;

            // 3. 构建偏移框（max_wh trick）
            var boxes = new Box[n];
            for (int k = 0; k < n; k++)
            {
                int i = order[k];
                float offset = 0f;
                if (!agnostic && classIds != null)
                    offset = (float)(classIds[i] * (long)maxWh);
                boxes[k] = new Box
                {
                    X1 = x1[i] + offset,
                    Y1 = y1[i] + offset,
                    X2 = x2[i] + offset,
                    Y2 = y2[i] + offset
                };
            }

            // 4. 贪婪 NMS（等效 torchvision.ops.nms）
            var keep = new bool[n];
            for (int i = 0; i < n; i++) keep[i] = true;

            for (int i = 0; i < n; i++)
            {
                if (!keep[i]) continue;
                for (int j = i + 1; j < n; j++)
                {
                    if (!keep[j]) continue;
                    if (ComputeBoxIoU(boxes[i], boxes[j]) > iouThreshold)
                        keep[j] = false;
                }
            }

            // 5. 收集结果（限制 maxDet），映射回原始索引
            var result = new List<int>(System.Math.Min(maxDet, n));
            for (int k = 0; k < n && result.Count < maxDet; k++)
                if (keep[k]) result.Add(order[k]);

            return result;
        }

        /// <summary>
        /// <see cref="BboxDetection"/> 便捷重载：从检测列表中提取框参数，
        /// 调用底层 <see cref="NonMaxSuppression"/>，返回过滤后的检测列表。
        /// 附加数据随对象引用保留（NMS 只重组列表，不改对象）。
        /// </summary>
        /// <param name="detections">输入检测列表（会被原地按置信度降序排序）</param>
        /// <param name="iouThreshold">IoU 抑制阈值</param>
        /// <param name="agnostic">类别无关模式</param>
        /// <param name="maxDet">最多保留检测数</param>
        /// <param name="maxNms">参与 NMS 的最大框数</param>
        /// <returns>过滤后的检测列表</returns>
        public static List<BboxDetection> NonMaxSuppression(
            List<BboxDetection> detections,
            float iouThreshold,
            bool agnostic = false,
            int maxDet = 300,
            int maxNms = 30000)
        {
            if (detections.Count == 0) return detections;

            // 提取数组
            int n = detections.Count;
            var x1Arr = new float[n];
            var y1Arr = new float[n];
            var x2Arr = new float[n];
            var y2Arr = new float[n];
            var scoresArr = new float[n];
            var classIdsArr = new int[n];

            for (int i = 0; i < n; i++)
            {
                var d = detections[i];
                x1Arr[i] = d.X;
                y1Arr[i] = d.Y;
                x2Arr[i] = d.X + d.Width;
                y2Arr[i] = d.Y + d.Height;
                scoresArr[i] = d.Confidence;
                classIdsArr[i] = d.ClassId;
            }

            // 调用底层
            var keepIndices = NonMaxSuppression(
                x1Arr, y1Arr, x2Arr, y2Arr,
                scoresArr, classIdsArr,
                iouThreshold, agnostic, maxDet, maxNms);

            // 筛选结果
            var result = new List<BboxDetection>(keepIndices.Count);
            foreach (var idx in keepIndices)
                result.Add(detections[idx]);

            return result;
        }

        /// <summary>Compute IoU (Intersection over Union) between two axis-aligned boxes.</summary>
        public static float ComputeBoxIoU(
            float ax1, float ay1, float ax2, float ay2,
            float bx1, float by1, float bx2, float by2)
        {
            float interX1 = Math.Max(ax1, bx1);
            float interY1 = Math.Max(ay1, by1);
            float interX2 = Math.Min(ax2, bx2);
            float interY2 = Math.Min(ay2, by2);

            if (interX2 <= interX1 || interY2 <= interY1)
                return 0f;

            float interArea = (interX2 - interX1) * (interY2 - interY1);
            float areaA = (ax2 - ax1) * (ay2 - ay1);
            float areaB = (bx2 - bx1) * (by2 - by1);
            return interArea / (areaA + areaB - interArea);
        }

        /// <summary>Internal box struct for NMS IoU computation.</summary>
        private struct Box
        {
            public float X1, Y1, X2, Y2;
        }

        /// <summary>Struct-based IoU overload for internal NMS loop.</summary>
        private static float ComputeBoxIoU(Box a, Box b)
        {
            return ComputeBoxIoU(a.X1, a.Y1, a.X2, a.Y2, b.X1, b.Y1, b.X2, b.Y2);
        }
    }
}
