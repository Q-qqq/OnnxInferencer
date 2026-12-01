using System;
using System.Collections.Generic;
using System.Linq;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// 切片窗口 (xmin, ymin, xmax, ymax)，坐标在原图像素系。
    /// </summary>
    public readonly struct SliceWindow
    {
        public int XMin { get; }
        public int YMin { get; }
        public int XMax { get; }
        public int YMax { get; }

        public int Width => XMax - XMin;
        public int Height => YMax - YMin;

        public SliceWindow(int xMin, int yMin, int xMax, int yMax)
        {
            XMin = xMin;
            YMin = yMin;
            XMax = xMax;
            YMax = yMax;
        }
    }

    /// <summary>
    /// SAHI 切片几何、检测/分割 Greedy-NMM 合并、语义 class map 拼接。
    /// 对齐 OpenLY <c>slice_utils.get_sahi_slices</c> / <c>slice_results</c> / <c>merge_semantic_class_maps</c>。
    /// </summary>
    public static class SliceOps
    {
        /// <summary>将重叠比例钳到 [0, 0.99)，避免步进为 0。</summary>
        public static float ClampOverlap(float ratio)
        {
            if (float.IsNaN(ratio) || float.IsInfinity(ratio))
                return 0.25f;
            return Math.Min(Math.Max(ratio, 0f), 0.99f);
        }

        /// <summary>
        /// 计算 SAHI 切片窗口。完全相同的窗口只保留一次。
        /// </summary>
        public static List<SliceWindow> GetSahiSlices(
            int oriW, int oriH, int sliceW, int sliceH, float overlapWR, float overlapHR)
        {
            if (oriW <= 0 || oriH <= 0)
                return new List<SliceWindow>();
            if (sliceW <= 0 || sliceH <= 0)
                throw new ArgumentException($"slice_w/slice_h 必须 > 0，当前={sliceW}x{sliceH}");

            overlapWR = ClampOverlap(overlapWR);
            overlapHR = ClampOverlap(overlapHR);

            int overlapX = (int)(sliceW * overlapWR);
            int overlapY = (int)(sliceH * overlapHR);
            int stepX = Math.Max(1, sliceW - overlapX);
            int stepY = Math.Max(1, sliceH - overlapY);

            var slices = new List<SliceWindow>();
            var seen = new HashSet<(int, int, int, int)>();

            int yMin = 0;
            int yMax = 0;
            while (yMax < oriH)
            {
                yMax = yMin + sliceH;
                int xMin = 0;
                int xMax = 0;
                while (xMax < oriW)
                {
                    xMax = xMin + sliceW;
                    int xmin, ymin, xmax, ymax;
                    if (yMax > oriH || xMax > oriW)
                    {
                        xmax = Math.Min(oriW, xMax);
                        ymax = Math.Min(oriH, yMax);
                        xmin = Math.Max(0, xmax - sliceW);
                        ymin = Math.Max(0, ymax - sliceH);
                    }
                    else
                    {
                        xmin = xMin;
                        ymin = yMin;
                        xmax = xMax;
                        ymax = yMax;
                    }

                    var key = (xmin, ymin, xmax, ymax);
                    if (seen.Add(key))
                        slices.Add(new SliceWindow(xmin, ymin, xmax, ymax));

                    xMin += stepX;
                    if (xMin >= oriW)
                        break;
                }

                yMin += stepY;
                if (yMin >= oriH)
                    break;
            }

            return slices;
        }

        /// <summary>
        /// 按置信度从高到低做 Greedy-NMM，返回 keep → 被并入的索引列表（不含 keep 自身）。
        /// </summary>
        public static Dictionary<int, List<int>> GreedyNmm(
            IReadOnlyList<float> x1, IReadOnlyList<float> y1,
            IReadOnlyList<float> x2, IReadOnlyList<float> y2,
            IReadOnlyList<float> scores,
            float matchThreshold,
            string matchMetric)
        {
            int n = x1.Count;
            var result = new Dictionary<int, List<int>>();
            if (n == 0)
                return result;
            if (n == 1)
            {
                result[0] = new List<int>();
                return result;
            }

            bool useIos = !string.Equals(matchMetric, "IOU", StringComparison.OrdinalIgnoreCase);
            var sim = PairwiseIouIos(x1, y1, x2, y2, useIos);

            var order = Enumerable.Range(0, n).OrderByDescending(i => scores[i]).ToList();
            var mergeTo = new int[n];
            for (int i = 0; i < n; i++)
                mergeTo[i] = -1;

            foreach (int idx in order)
            {
                if (mergeTo[idx] >= 0)
                    continue;
                mergeTo[idx] = idx;
                result[idx] = new List<int>();
                foreach (int other in order)
                {
                    if (other == idx || mergeTo[other] >= 0)
                        continue;
                    if (sim[idx, other] >= matchThreshold)
                    {
                        mergeTo[other] = idx;
                        result[idx].Add(other);
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// 逐类 Greedy-NMM 合并检测框：框取外接并集，分数取组内 max。
        /// 输入坐标须已在原图系。
        /// </summary>
        public static List<BboxDetection> MergeBboxDetections(
            List<BboxDetection> detections,
            float matchThreshold,
            string matchMetric)
        {
            if (detections == null || detections.Count == 0)
                return new List<BboxDetection>();

            var byClass = detections.GroupBy(d => d.ClassId);
            var merged = new List<BboxDetection>();

            foreach (var group in byClass)
            {
                var list = group.ToList();
                int n = list.Count;
                var x1 = new float[n];
                var y1 = new float[n];
                var x2 = new float[n];
                var y2 = new float[n];
                var scores = new float[n];
                for (int i = 0; i < n; i++)
                {
                    var d = list[i];
                    x1[i] = d.X;
                    y1[i] = d.Y;
                    x2[i] = d.X + d.Width;
                    y2[i] = d.Y + d.Height;
                    scores[i] = d.Confidence;
                }

                var keepMap = GreedyNmm(x1, y1, x2, y2, scores, matchThreshold, matchMetric);
                foreach (var kvp in keepMap)
                {
                    var indices = new List<int> { kvp.Key };
                    indices.AddRange(kvp.Value);

                    float mx1 = float.MaxValue, my1 = float.MaxValue;
                    float mx2 = float.MinValue, my2 = float.MinValue;
                    float maxConf = 0;
                    BboxDetection seed = null;
                    foreach (int idx in indices)
                    {
                        var d = list[idx];
                        seed ??= d;
                        mx1 = Math.Min(mx1, d.X);
                        my1 = Math.Min(my1, d.Y);
                        mx2 = Math.Max(mx2, d.X + d.Width);
                        my2 = Math.Max(my2, d.Y + d.Height);
                        maxConf = Math.Max(maxConf, d.Confidence);
                    }

                    merged.Add(new BboxDetection
                    {
                        ClassId = seed.ClassId,
                        ClassName = seed.ClassName,
                        Confidence = maxConf,
                        X = mx1,
                        Y = my1,
                        Width = mx2 - mx1,
                        Height = my2 - my1
                    });
                }
            }

            return merged;
        }

        /// <summary>
        /// 逐类 Greedy-NMM 合并实例分割：框外接并集 + 组内轮廓在并集框内栅格化后取最大外轮廓。
        /// </summary>
        public static List<SegmentDetection> MergeSegmentDetections(
            List<SegmentDetection> detections,
            float matchThreshold,
            string matchMetric)
        {
            if (detections == null || detections.Count == 0)
                return new List<SegmentDetection>();

            var byClass = detections.GroupBy(d => d.ClassId);
            var merged = new List<SegmentDetection>();

            foreach (var group in byClass)
            {
                var list = group.ToList();
                int n = list.Count;
                var x1 = new float[n];
                var y1 = new float[n];
                var x2 = new float[n];
                var y2 = new float[n];
                var scores = new float[n];
                for (int i = 0; i < n; i++)
                {
                    var d = list[i];
                    x1[i] = d.X;
                    y1[i] = d.Y;
                    x2[i] = d.X + d.Width;
                    y2[i] = d.Y + d.Height;
                    scores[i] = d.Confidence;
                }

                var keepMap = GreedyNmm(x1, y1, x2, y2, scores, matchThreshold, matchMetric);
                foreach (var kvp in keepMap)
                {
                    var indices = new List<int> { kvp.Key };
                    indices.AddRange(kvp.Value);

                    float mx1 = float.MaxValue, my1 = float.MaxValue;
                    float mx2 = float.MinValue, my2 = float.MinValue;
                    float maxConf = 0;
                    SegmentDetection seed = null;
                    var contours = new List<List<Point2f>>();
                    foreach (int idx in indices)
                    {
                        var d = list[idx];
                        seed ??= d;
                        mx1 = Math.Min(mx1, d.X);
                        my1 = Math.Min(my1, d.Y);
                        mx2 = Math.Max(mx2, d.X + d.Width);
                        my2 = Math.Max(my2, d.Y + d.Height);
                        maxConf = Math.Max(maxConf, d.Confidence);
                        if (d.MaskContour != null && d.MaskContour.Count >= 3)
                            contours.Add(d.MaskContour);
                    }

                    var seg = new SegmentDetection
                    {
                        ClassId = seed.ClassId,
                        ClassName = seed.ClassName,
                        Confidence = maxConf,
                        X = mx1,
                        Y = my1,
                        Width = mx2 - mx1,
                        Height = my2 - my1,
                        MaskContour = UnionContoursInRect(contours, mx1, my1, mx2, my2)
                    };
                    merged.Add(seg);
                }
            }

            return merged;
        }

        /// <summary>
        /// 将切片 class map 拼回原图。未写入处优先填入；重叠时前景覆盖背景；
        /// ignore(255) 不覆盖已有前景。传入 confMaps 时分数图跟随同一批像素写入。
        /// </summary>
        /// <returns>
        /// classMap（CV_8UC1）；若传入 confMaps 则 confMap（CV_32FC1），否则 confMap 为 null。
        /// 调用方负责 Dispose。
        /// </returns>
        public static (Mat classMap, Mat confMap) MergeSemanticClassMaps(
            IReadOnlyList<Mat> sliceMaps,
            IReadOnlyList<SliceWindow> sliceBoxes,
            int oriH, int oriW,
            IReadOnlyList<Mat> confMaps = null)
        {
            if (sliceMaps == null || sliceBoxes == null || sliceMaps.Count != sliceBoxes.Count)
                throw new ArgumentException("sliceMaps 与 sliceBoxes 数量须一致");

            var canvas = new Mat(oriH, oriW, MatType.CV_8UC1, Scalar.All(255));
            Mat confCanvas = confMaps != null
                ? new Mat(oriH, oriW, MatType.CV_32FC1, Scalar.All(0))
                : null;

            try
            {
                for (int i = 0; i < sliceMaps.Count; i++)
                {
                    var slc = sliceBoxes[i];
                    int winH = slc.Height;
                    int winW = slc.Width;
                    if (winH <= 0 || winW <= 0)
                        continue;

                    Mat pred = sliceMaps[i];
                    Mat predResized = null;
                    if (pred.Rows != winH || pred.Cols != winW)
                    {
                        predResized = new Mat();
                        Cv2.Resize(pred, predResized, new Size(winW, winH), 0, 0, InterpolationFlags.Nearest);
                        pred = predResized;
                    }

                    Mat conf = confMaps != null ? confMaps[i] : null;
                    Mat confResized = null;
                    if (conf != null && (conf.Rows != winH || conf.Cols != winW))
                    {
                        confResized = new Mat();
                        Cv2.Resize(conf, confResized, new Size(winW, winH), 0, 0, InterpolationFlags.Linear);
                        conf = confResized;
                    }

                    try
                    {
                        using var region = new Mat(canvas, new Rect(slc.XMin, slc.YMin, winW, winH));
                        Mat confRegion = null;
                        if (confCanvas != null)
                            confRegion = new Mat(confCanvas, new Rect(slc.XMin, slc.YMin, winW, winH));

                        unsafe
                        {
                            for (int y = 0; y < winH; y++)
                            {
                                byte* regRow = (byte*)region.Ptr(y);
                                byte* predRow = (byte*)pred.Ptr(y);
                                float* confRegRow = confRegion != null ? (float*)confRegion.Ptr(y) : null;
                                float* confPredRow = conf != null ? (float*)conf.Ptr(y) : null;

                                for (int x = 0; x < winW; x++)
                                {
                                    byte cur = regRow[x];
                                    byte p = predRow[x];
                                    if (cur == 255)
                                    {
                                        regRow[x] = p;
                                        if (confRegRow != null && confPredRow != null)
                                            confRegRow[x] = confPredRow[x];
                                    }
                                    else if (cur == 0 && p != 0 && p != 255)
                                    {
                                        regRow[x] = p;
                                        if (confRegRow != null && confPredRow != null)
                                            confRegRow[x] = confPredRow[x];
                                    }
                                }
                            }
                        }

                        confRegion?.Dispose();
                    }
                    finally
                    {
                        predResized?.Dispose();
                        confResized?.Dispose();
                    }
                }

                // 尚未写入处（255）→ 背景 0
                unsafe
                {
                    for (int y = 0; y < oriH; y++)
                    {
                        byte* row = (byte*)canvas.Ptr(y);
                        for (int x = 0; x < oriW; x++)
                        {
                            if (row[x] == 255)
                                row[x] = 0;
                        }
                    }
                }
            }
            catch
            {
                canvas.Dispose();
                confCanvas?.Dispose();
                throw;
            }

            return (canvas, confCanvas);
        }

        /// <summary>
        /// 在并集矩形内把多条轮廓栅格化后取最大外轮廓，映射回原图坐标。
        /// 无有效轮廓时返回 null。
        /// </summary>
        private static List<Point2f> UnionContoursInRect(
            List<List<Point2f>> contours, float x1, float y1, float x2, float y2)
        {
            if (contours == null || contours.Count == 0)
                return null;

            int ox = Math.Max(0, (int)Math.Floor(x1));
            int oy = Math.Max(0, (int)Math.Floor(y1));
            int ow = Math.Max(1, (int)Math.Ceiling(x2) - ox);
            int oh = Math.Max(1, (int)Math.Ceiling(y2) - oy);

            using var mask = new Mat(oh, ow, MatType.CV_8UC1, Scalar.All(0));
            foreach (var c in contours)
            {
                if (c == null || c.Count < 3)
                    continue;
                var pts = c.Select(p => new Point(
                    (int)Math.Round(p.X - ox),
                    (int)Math.Round(p.Y - oy))).ToArray();
                Cv2.FillPoly(mask, new[] { pts }, Scalar.White);
            }

            Cv2.FindContours(mask, out Point[][] found, out _,
                RetrievalModes.External, ContourApproximationModes.ApproxSimple);
            if (found == null || found.Length == 0)
                return null;

            var largest = found.OrderByDescending(c => Cv2.ContourArea(c)).First();
            if (largest.Length < 3)
                return null;

            return largest.Select(p => new Point2f(p.X + ox, p.Y + oy)).ToList();
        }

        private static float[,] PairwiseIouIos(
            IReadOnlyList<float> x1, IReadOnlyList<float> y1,
            IReadOnlyList<float> x2, IReadOnlyList<float> y2,
            bool useIos)
        {
            int n = x1.Count;
            var area = new float[n];
            for (int i = 0; i < n; i++)
                area[i] = Math.Max(0, x2[i] - x1[i]) * Math.Max(0, y2[i] - y1[i]);

            var sim = new float[n, n];
            for (int i = 0; i < n; i++)
            {
                for (int j = i; j < n; j++)
                {
                    float ix1 = Math.Max(x1[i], x1[j]);
                    float iy1 = Math.Max(y1[i], y1[j]);
                    float ix2 = Math.Min(x2[i], x2[j]);
                    float iy2 = Math.Min(y2[i], y2[j]);
                    float inter = 0;
                    if (ix2 > ix1 && iy2 > iy1)
                        inter = (ix2 - ix1) * (iy2 - iy1);

                    float v;
                    if (useIos)
                    {
                        float smaller = Math.Min(area[i], area[j]);
                        v = inter / (smaller + 1e-9f);
                    }
                    else
                    {
                        v = inter / (area[i] + area[j] - inter + 1e-9f);
                    }

                    sim[i, j] = v;
                    sim[j, i] = v;
                }
            }

            return sim;
        }
    }
}
