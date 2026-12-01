using System;
using System.Collections.Generic;
using System.Linq;

namespace OnnxEngine
{
    /// <summary>
    /// 线段后处理：过滤、共线合并、端点细化、灭点方向分组。
    /// </summary>
    internal static class LineFilter
    {
        /// <summary>线段沿场图采样得到的质量与灰度指标。</summary>
        private struct LineMeasure
        {
            public double Score;
            public double MeanGray;
            public bool HasGray;
        }

        /// <summary>带质量分和箭头方向位置的候选线段。</summary>
        private sealed class RankedLine
        {
            public RankedLine(DeepLsdLine line, double score, double position)
            {
                Line = line;
                Score = score;
                Position = position;
            }

            public DeepLsdLine Line { get; }

            public double Score { get; }

            /// <summary>中点沿搜索方向的投影距离（相对区域原点）。</summary>
            public double Position { get; }

            /// <summary>与线样板的共线度（仅在启用线样板时有效）。</summary>
            public double Collinearity { get; set; }
        }

        /// <summary>
        /// 对 LSD 原始线段执行完整后处理。
        /// 候选数与最大线数无关（固定取足量），这里依次做位置、灰度对比度、极性和长度筛选，
        /// 再沿区域箭头方向排序，从起始序号开始取线；不直接拿最高分的单条线。
        /// </summary>
        /// <param name="rawLines">LSD 输出线段（ROI 坐标）。</param>
        /// <param name="distanceField">模型输出的距离场（ROI 分辨率）。</param>
        /// <param name="lineLevel">线方向场（ROI 分辨率）。</param>
        /// <param name="gradientX">图像梯度 X 分量，用于线段级灰度/极性采样。</param>
        /// <param name="gradientY">图像梯度 Y 分量，用于线段级灰度/极性采样。</param>
        /// <param name="fieldWidth">场图宽度。</param>
        /// <param name="fieldHeight">场图高度。</param>
        /// <param name="options">提线与后处理参数，含 ROI 偏移、区域多边形与搜索起点。</param>
        /// <param name="matchedCount">通过全部筛选、尚未按起始序号截取的线段数量。</param>
        public static List<DeepLsdLine> Process(
            LsdLineNative[] rawLines,
            float[] distanceField,
            float[] lineLevel,
            float[] gradientX,
            float[] gradientY,
            int fieldWidth,
            int fieldHeight,
            DeepLsdLineOptions options,
            out int matchedCount)
        {
            matchedCount = 0;
            var result = new List<DeepLsdLine>();
            if (rawLines == null || rawLines.Length == 0 || options == null)
                return result;

            int offsetX = options.OffsetX;
            int offsetY = options.OffsetY;
            double minLength = Math.Max(0.0, options.MinLineLength);
            double nfaThreshold = options.NfaThreshold;
            double grayThreshold = Math.Max(0.0, options.GrayGradientThreshold);
            bool hasField = distanceField != null && lineLevel != null
                            && fieldWidth > 0 && fieldHeight > 0;
            bool hasImageGradient = gradientX != null && gradientY != null
                                    && fieldWidth > 0 && fieldHeight > 0;
            bool requirePolarity = hasField && hasImageGradient && options.Polarity != EdgePolarity.Any;
            bool hasSearch = TryNormalize(options.SearchDirX, options.SearchDirY, out double sx, out double sy);
            double targetPolarity = options.Polarity == EdgePolarity.LightToDark
                ? Math.Atan2(-sy, -sx)
                : Math.Atan2(sy, sx);

            double minAngle = Math.Max(0.0, options.MinAngleDeg);
            double maxAngle = Math.Min(180.0, options.MaxAngleDeg);
            // min>max 视为跨越 0°/180° 的环绕区间（例如 170–10 表示近水平），不再对调。
            bool angleFilterActive = minAngle > 0.0 || maxAngle < 180.0 || minAngle > maxAngle;
            // 合并会轻微改变方向，粗筛留出容差，避免把能合并进合法角度的短段提前删掉。
            double prefilterMargin = options.MergeCollinear
                ? Math.Max(1.0, options.MergeAngleToleranceDeg * 2.0)
                : 0.0;

            // 1. 基础筛选：NFA + 角度粗筛。最小长度不在这里做——短段可能是长边的组成段，
            //    提前剔除会导致合并后的长线在 MinLineLength 较大时消失。
            var candidates = new List<DeepLsdLine>();
            int id = 0;
            foreach (var raw in rawLines)
            {
                var line = new DeepLsdLine
                {
                    LineId = id++,
                    X1 = raw.X1 + offsetX,
                    Y1 = raw.Y1 + offsetY,
                    X2 = raw.X2 + offsetX,
                    Y2 = raw.Y2 + offsetY,
                    Width = raw.Width,
                    Precision = raw.P,
                    NegLogNfa = raw.NegLogNfa
                };

                if (line.NegLogNfa < nfaThreshold)
                    continue;
                if (angleFilterActive)
                {
                    double rawAngle = GetImageAngle(line, options.CropToImage);
                    if (!AngleInRange(rawAngle, minAngle, maxAngle, prefilterMargin))
                        continue;
                }

                candidates.Add(line);
            }

            // 2. 端点细化。
            if (options.RefineEndpoints && distanceField != null)
            {
                foreach (var line in candidates)
                    RefineEndpoints(line, distanceField, fieldWidth, fieldHeight, options.RefineRadius, offsetX, offsetY);
            }

            // 3. 共线合并。
            if (options.MergeCollinear && candidates.Count > 1)
            {
                candidates = MergeCollinear(
                    candidates,
                    options.MergeAngleToleranceDeg,
                    options.MergeNormalTolerancePx,
                    options.MergeGapPx);
            }

            // 3.5 长度与角度按最终线段（合并/细化后）过滤。
            if (candidates.Count > 0)
            {
                var accepted = new List<DeepLsdLine>(candidates.Count);
                foreach (var line in candidates)
                {
                    if (line.Length < minLength)
                        continue;

                    double angle = GetImageAngle(line, options.CropToImage);
                    if (angleFilterActive && !AngleInRange(angle, minAngle, maxAngle, 0.0))
                        continue;

                    accepted.Add(line);
                }
                candidates = accepted;
            }

            // 4. 位置（检测窗 + 实际区域多边形）、灰度对比度、极性筛选，同时计算质量分。
            var ranked = new List<RankedLine>(candidates.Count);
            foreach (var line in candidates)
            {
                if (!IsInsideDetectionWindow(line, fieldWidth, fieldHeight, offsetX, offsetY))
                    continue;
                if (!IsInsideRegion(line.MidX, line.MidY, options.RegionPolygon))
                    continue;

                bool measured = TryMeasureLine(
                    line,
                    distanceField,
                    lineLevel,
                    gradientX,
                    gradientY,
                    fieldWidth,
                    fieldHeight,
                    offsetX,
                    offsetY,
                    targetPolarity,
                    requirePolarity,
                    out LineMeasure measure);

                if (!measured && requirePolarity)
                    continue;
                // 场图采样不足时 TryMeasureLine 可能失败，但灰度已算出来，仍按阈值过滤。
                if (grayThreshold > 0 && measure.HasGray && measure.MeanGray < grayThreshold)
                    continue;

                line.GrayGradient = measure.HasGray ? measure.MeanGray : 0.0;

                if (requirePolarity && hasSearch)
                {
                    double dx = line.X2 - line.X1;
                    double dy = line.Y2 - line.Y1;
                    OrientAlongSearch(line, dx, dy, line.Length, sx, sy);
                }

                // 中点投影到区域箭头方向，作为“第几条边”的位置坐标。
                double position = (line.MidX - options.SearchOriginX) * sx
                                  + (line.MidY - options.SearchOriginY) * sy;
                ranked.Add(new RankedLine(line, measured ? measure.Score : 0.0, position));
            }

            // 5. 先按箭头方向记位置序号；启用线样板时再按共线度重新排序选线。
            ranked.Sort(CompareByPosition);
            for (int i = 0; i < ranked.Count; i++)
                ranked[i].Line.PositionIndex = i + 1;

            matchedCount = ranked.Count;
            List<RankedLine> selection = ranked;
            int start = Math.Max(1, options.PositionIndex) - 1;

            if (options.UseLineTemplate)
            {
                var collinear = new List<RankedLine>();
                foreach (RankedLine candidate in ranked)
                {
                    if (!TryGetTemplateCollinearity(candidate.Line, options, out double collinearity))
                        continue;

                    candidate.Line.TemplateCollinearity = collinearity;
                    candidate.Collinearity = collinearity;
                    if (collinearity < options.TemplateMinCollinearity)
                        continue;

                    collinear.Add(candidate);
                }

                collinear.Sort(CompareByCollinearity);
                selection = collinear;
                start = 0;
                matchedCount = collinear.Count;
            }

            int take = Math.Max(1, options.MaxLineCount);
            for (int i = start; i < selection.Count && result.Count < take; i++)
            {
                DeepLsdLine line = selection[i].Line;
                line.LineId = result.Count;
                result.Add(line);
            }

            if (options.GroupByVanishingPoint && result.Count > 1)
                GroupByVanishingPoint(result, options.VanishingPointTolerancePx);

            return result;
        }

        /// <summary>
        /// 把裁图坐标系下的线段角度换算回原图角度；没有仿射矩阵时直接返回裁图角度。
        /// </summary>
        private static double GetImageAngle(DeepLsdLine line, double[] cropToImage)
        {
            if (cropToImage == null || cropToImage.Length < 6)
                return line.AngleDeg;

            double radians = line.AngleDeg * Math.PI / 180.0;
            double dx = Math.Cos(radians);
            double dy = Math.Sin(radians);
            double ix = cropToImage[0] * dx + cropToImage[1] * dy;
            double iy = cropToImage[3] * dx + cropToImage[4] * dy;
            return Mod(Math.Atan2(iy, ix) * 180.0 / Math.PI, 180.0);
        }

        /// <summary>
        /// 无向线角度是否落在 [minDeg, maxDeg]（度，周期 180°）。
        /// min&gt;max 表示跨越 0°/180° 的环绕区间；margin 向两侧扩容差。
        /// 0° 与 180° 在拓扑上相接，扩容差越界时走环绕分支，避免近水平线因 LSD 端点朝向落在 179° 被误删。
        /// </summary>
        private static bool AngleInRange(double angleDeg, double minDeg, double maxDeg, double marginDeg)
        {
            double angle = Mod(angleDeg, 180.0);
            double margin = Math.Max(0.0, marginDeg);

            if (minDeg <= maxDeg)
            {
                double lo = minDeg - margin;
                double hi = maxDeg + margin;
                if (angle >= lo && angle <= hi)
                    return true;
                // 容差或区间贴到 0/180 切口时，另一侧等价角度也算命中。
                if (lo < 0.0 && angle >= 180.0 + lo)
                    return true;
                if (hi > 180.0 && angle <= hi - 180.0)
                    return true;
                // 区间本身从 0° 起（近水平）：把 180°−width 一侧一并纳入。
                if (minDeg <= 1e-9 && angle >= 180.0 - (maxDeg - minDeg) - margin)
                    return true;
                // 区间贴到 180°：把靠近 0° 的一侧一并纳入。
                if (maxDeg >= 180.0 - 1e-9 && angle <= (maxDeg - minDeg) + margin)
                    return true;
                return false;
            }

            // 显式环绕：例如 170–10 → [170,180) ∪ [0,10]
            double wrapLo = minDeg - margin;
            double wrapHi = maxDeg + margin;
            return angle >= wrapLo || angle <= wrapHi;
        }

        /// <summary>
        /// 线样板共线度：方向夹角余弦 × 垂距高斯衰减，范围 0–1。
        /// 角度容差、法向容差大于 0 时先做硬剔除，再给通过者打分。
        /// 只看候选线与样板所在无限直线的共线程度，不要求沿样板方向重叠。
        /// </summary>
        private static bool TryGetTemplateCollinearity(
            DeepLsdLine line,
            DeepLsdLineOptions options,
            out double collinearity)
        {
            collinearity = 0;

            double tx = options.TemplateX2 - options.TemplateX1;
            double ty = options.TemplateY2 - options.TemplateY1;
            double templateLength = Math.Sqrt(tx * tx + ty * ty);
            if (templateLength < 1e-6)
                return false;

            double dx = line.X2 - line.X1;
            double dy = line.Y2 - line.Y1;
            double lineLength = Math.Sqrt(dx * dx + dy * dy);
            if (lineLength < 1e-6)
                return false;

            double templateUx = tx / templateLength;
            double templateUy = ty / templateLength;
            double lineUx = dx / lineLength;
            double lineUy = dy / lineLength;

            // 无向线：平行或反平行都为 1，垂直为 0。夹角范围 0–90°。
            double angleScore = Math.Abs(lineUx * templateUx + lineUy * templateUy);
            if (angleScore > 1.0)
                angleScore = 1.0;
            double angleDeg = Math.Acos(angleScore) * 180.0 / Math.PI;
            if (options.TemplateAngleToleranceDeg > 0
                && angleDeg > options.TemplateAngleToleranceDeg)
                return false;

            double normalX = -templateUy;
            double normalY = templateUx;
            double distance = Math.Abs(
                (line.MidX - options.TemplateX1) * normalX
                + (line.MidY - options.TemplateY1) * normalY);

            double normalTolerance = options.TemplateDistanceTolerancePx;
            if (normalTolerance < 0)
                normalTolerance = 0;
            if (distance > normalTolerance)
                return false;

            double tolerance = Math.Max(1e-6, normalTolerance);
            double ratio = distance / tolerance;
            double distanceScore = Math.Exp(-ratio * ratio);

            collinearity = angleScore * distanceScore;
            return true;
        }

        /// <summary>
        /// 线样板模式：共线度高的在前，其次场图得分、长度、NFA。
        /// </summary>
        private static int CompareByCollinearity(RankedLine a, RankedLine b)
        {
            int compare = b.Collinearity.CompareTo(a.Collinearity);
            if (compare != 0)
                return compare;
            compare = b.Score.CompareTo(a.Score);
            if (compare != 0)
                return compare;
            compare = b.Line.Length.CompareTo(a.Line.Length);
            if (compare != 0)
                return compare;
            return b.Line.NegLogNfa.CompareTo(a.Line.NegLogNfa);
        }

        /// <summary>
        /// 沿搜索方向的位置排序：离区域原点近的在前；
        /// 位置相同时再按场图得分、长度、NFA 排。
        /// </summary>
        private static int CompareByPosition(RankedLine a, RankedLine b)
        {
            int compare = a.Position.CompareTo(b.Position);
            if (compare != 0)
                return compare;
            compare = b.Score.CompareTo(a.Score);
            if (compare != 0)
                return compare;
            compare = b.Line.Length.CompareTo(a.Line.Length);
            if (compare != 0)
                return compare;
            return b.Line.NegLogNfa.CompareTo(a.Line.NegLogNfa);
        }

        /// <summary>
        /// 沿线段采样，同时得到场图质量分与灰度对比度。
        /// 要求极性时，方向或极性不一致的线直接判定为不通过。
        /// </summary>
        private static bool TryMeasureLine(
            DeepLsdLine line,
            float[] distanceField,
            float[] lineLevel,
            float[] gradientX,
            float[] gradientY,
            int fieldWidth,
            int fieldHeight,
            int offsetX,
            int offsetY,
            double targetPolarity,
            bool requirePolarity,
            out LineMeasure measure)
        {
            measure = default;
            if (line == null)
                return false;

            double dx = line.X2 - line.X1;
            double dy = line.Y2 - line.Y1;
            double length = Math.Sqrt(dx * dx + dy * dy);
            if (length < 1)
                return false;

            bool hasField = distanceField != null && lineLevel != null
                            && fieldWidth > 0 && fieldHeight > 0;
            bool hasImageGradient = gradientX != null && gradientY != null
                                    && fieldWidth > 0 && fieldHeight > 0;
            if (!hasField && !hasImageGradient)
                return true;

            int fieldCount = fieldWidth * fieldHeight;
            double lineAngle = Mod(Math.Atan2(dy, dx), Math.PI);
            double targetCos = Math.Cos(targetPolarity);
            double targetSin = Math.Sin(targetPolarity);
            double magSum = 0;
            double dirSum = 0;
            double polSum = 0;
            double polWeight = 0;
            double graySum = 0;
            int fieldSamples = 0;
            int graySamples = 0;
            const int steps = 9;

            for (int i = 0; i < steps; i++)
            {
                double t = (i + 1) / (double)(steps + 1);
                int col = (int)Math.Round(line.X1 + dx * t - offsetX);
                int row = (int)Math.Round(line.Y1 + dy * t - offsetY);
                if (col < 0 || row < 0 || col >= fieldWidth || row >= fieldHeight)
                    continue;

                int index = row * fieldWidth + col;
                if (index < 0 || index >= fieldCount)
                    continue;

                double gx = 0;
                double gy = 0;
                double grayMag = 0;
                if (hasImageGradient && index < gradientX.Length && index < gradientY.Length)
                {
                    gx = gradientX[index];
                    gy = gradientY[index];
                    grayMag = Math.Sqrt(gx * gx + gy * gy);
                    graySum += grayMag;
                    graySamples++;
                }

                if (!hasField
                    || index >= distanceField.Length
                    || index >= lineLevel.Length)
                    continue;

                float mag = 5.0f - distanceField[index];
                if (mag < 0f) mag = 0f;
                double dirAlign = Math.Cos(AngleDistancePi(lineLevel[index], lineAngle));
                magSum += mag;
                dirSum += dirAlign;
                // 幅值加权极性：强边缘主导投票，平坦噪声几乎不计分。
                if (hasImageGradient && grayMag > 1e-9)
                {
                    polSum += gx * targetCos + gy * targetSin;
                    polWeight += grayMag;
                }
                fieldSamples++;
            }

            measure.HasGray = hasImageGradient && graySamples > 0;
            measure.MeanGray = graySamples > 0 ? graySum / graySamples : 0.0;

            if (!hasField)
                return true;
            if (fieldSamples < 3)
                return false;

            double meanMag = magSum / fieldSamples;
            double meanDir = dirSum / fieldSamples;
            double meanPol = polWeight > 1e-9 ? polSum / polWeight : 0.0;
            // 极性只看方向一致性；meanMag 仍进入质量分，但不单独作为硬门槛，
            // 避免距离场略大于 5 的弱脊线在开极性时被整段丢掉。
            if (requirePolarity && (meanDir <= 0 || meanPol <= 0))
                return false;

            measure.Score = meanMag
                * Math.Max(0.0, meanDir)
                * (requirePolarity ? Math.Max(0.0, meanPol) : 1.0);
            return true;
        }

        /// <summary>
        /// 线段端点必须落在检测窗口内（允许 2 像素细化越界）。
        /// </summary>
        private static bool IsInsideDetectionWindow(
            DeepLsdLine line,
            int fieldWidth,
            int fieldHeight,
            int offsetX,
            int offsetY)
        {
            if (fieldWidth <= 0 || fieldHeight <= 0)
                return true;

            const double tolerance = 2.0;
            return IsPointInside(line.X1 - offsetX, line.Y1 - offsetY, fieldWidth, fieldHeight, tolerance)
                && IsPointInside(line.X2 - offsetX, line.Y2 - offsetY, fieldWidth, fieldHeight, tolerance)
                && IsPointInside(line.MidX - offsetX, line.MidY - offsetY, fieldWidth, fieldHeight, tolerance);
        }

        private static bool IsPointInside(double x, double y, int width, int height, double tolerance)
        {
            return x >= -tolerance && y >= -tolerance
                && x <= width - 1 + tolerance
                && y <= height - 1 + tolerance;
        }

        /// <summary>
        /// 中点是否落在实际区域多边形内。区域是旋转矩形时，外接裁图会多出四个角，
        /// 这一层把角上的线剔掉。多边形为空时不做限制。
        /// </summary>
        private static bool IsInsideRegion(double x, double y, double[] polygon)
        {
            if (polygon == null || polygon.Length < 6 || (polygon.Length % 2) != 0)
                return true;

            bool inside = false;
            int count = polygon.Length / 2;
            for (int i = 0, j = count - 1; i < count; j = i++)
            {
                double xi = polygon[i * 2];
                double yi = polygon[i * 2 + 1];
                double xj = polygon[j * 2];
                double yj = polygon[j * 2 + 1];
                bool crosses = (yi > y) != (yj > y)
                    && x < (xj - xi) * (y - yi) / (yj - yi) + xi;
                if (crosses)
                    inside = !inside;
            }

            return inside;
        }

        private static double AngleDistancePi(double a, double b)
        {
            double difference = Math.Abs(Mod(a, Math.PI) - Mod(b, Math.PI));
            if (difference > Math.PI / 2.0)
                difference = Math.PI - difference;
            return difference;
        }

        private static double Mod(double value, double modulus)
        {
            double result = value % modulus;
            if (result < 0)
                result += modulus;
            return result;
        }

        /// <summary>
        /// 把线摆成搜索方向指向走向的右侧，与卡尺区域 X 向前、Y 沿边一致。
        /// </summary>
        private static void OrientAlongSearch(
            DeepLsdLine line,
            double dx,
            double dy,
            double length,
            double sx,
            double sy)
        {
            if (length < 1e-6)
                return;
            double nx = -dy / length;
            double ny = dx / length;
            if (sx * nx + sy * ny > 0)
                SwapEndpoints(line);
        }

        private static bool TryNormalize(double x, double y, out double nx, out double ny)
        {
            double length = Math.Sqrt(x * x + y * y);
            if (length < 1e-6)
            {
                nx = 1;
                ny = 0;
                return false;
            }

            nx = x / length;
            ny = y / length;
            return true;
        }

        private static void SwapEndpoints(DeepLsdLine line)
        {
            double x = line.X1;
            double y = line.Y1;
            line.X1 = line.X2;
            line.Y1 = line.Y2;
            line.X2 = x;
            line.Y2 = y;
        }

        /// <summary>
        /// 将端点沿线段法线吸附到距离场局部极小值，避免正方形窗口跳到相邻边上。
        /// </summary>
        private static void RefineEndpoints(
            DeepLsdLine line,
            float[] distanceField,
            int fieldWidth,
            int fieldHeight,
            int radius,
            int offsetX,
            int offsetY)
        {
            if (radius <= 0)
                return;

            double dx = line.X2 - line.X1;
            double dy = line.Y2 - line.Y1;
            double length = Math.Sqrt(dx * dx + dy * dy);
            if (length < 1e-6)
                return;

            double nx = -dy / length;
            double ny = dx / length;

            double refinedY1;
            double refinedY2;
            line.X1 = RefinePointAlongNormal(
                line.X1, line.Y1, nx, ny, distanceField, fieldWidth, fieldHeight, radius, offsetX, offsetY, out refinedY1);
            line.Y1 = refinedY1;
            line.X2 = RefinePointAlongNormal(
                line.X2, line.Y2, nx, ny, distanceField, fieldWidth, fieldHeight, radius, offsetX, offsetY, out refinedY2);
            line.Y2 = refinedY2;
        }

        private static double RefinePointAlongNormal(
            double x,
            double y,
            double nx,
            double ny,
            float[] distanceField,
            int fieldWidth,
            int fieldHeight,
            int radius,
            int offsetX,
            int offsetY,
            out double refinedY)
        {
            refinedY = y;
            int centerX = (int)Math.Round(x) - offsetX;
            int centerY = (int)Math.Round(y) - offsetY;
            if (centerX < 0 || centerY < 0 || centerX >= fieldWidth || centerY >= fieldHeight)
                return x;

            int sampleCount = 2 * radius + 1;
            var values = new float[sampleCount];
            var valid = new bool[sampleCount];
            for (int k = -radius; k <= radius; k++)
            {
                int xx = (int)Math.Round(centerX + k * nx);
                int yy = (int)Math.Round(centerY + k * ny);
                if (xx < 0 || yy < 0 || xx >= fieldWidth || yy >= fieldHeight)
                    continue;
                int index = yy * fieldWidth + xx;
                if (index < 0 || index >= distanceField.Length)
                    continue;
                values[k + radius] = distanceField[index];
                valid[k + radius] = true;
            }

            int centerSlot = radius;
            if (!valid[centerSlot])
                return x;

            int bestSlot = centerSlot;
            float bestValue = values[centerSlot];
            for (int slot = 0; slot < sampleCount; slot++)
            {
                if (!valid[slot] || values[slot] >= bestValue)
                    continue;
                bestValue = values[slot];
                bestSlot = slot;
            }

            // 只接受局部极小：单调下滑到窗口边缘时保持原点，避免被拖出脊线。
            bool leftOk = bestSlot == 0 || !valid[bestSlot - 1] || values[bestSlot] <= values[bestSlot - 1];
            bool rightOk = bestSlot == sampleCount - 1 || !valid[bestSlot + 1] || values[bestSlot] <= values[bestSlot + 1];
            if (!leftOk || !rightOk)
                return x;

            int bestK = bestSlot - radius;
            refinedY = y + bestK * ny;
            return x + bestK * nx;
        }

        /// <summary>
        /// 共线线段合并：按（方向, 法向偏移）分桶后只比较邻近桶，再用并查集分组，
        /// 每组做一次最小二乘方向的直线拟合。法向容差与沿线间隙分开，
        /// 前者防止把靠得很近的平行边合并，后者只控制断点允许的缝隙。
        /// </summary>
        private static List<DeepLsdLine> MergeCollinear(
            List<DeepLsdLine> lines,
            double angleToleranceDeg,
            double normalTolerancePx,
            double gapPx)
        {
            int count = lines.Count;
            if (count < 2)
                return new List<DeepLsdLine>(lines);

            double angleTolerance = Math.Max(1e-6, angleToleranceDeg * Math.PI / 180.0);
            double normalTolerance = Math.Max(0.0, normalTolerancePx);
            double gap = Math.Max(0.0, gapPx);
            double rhoBinSize = Math.Max(0.5, normalTolerance);
            int angleBins = Math.Max(1, (int)Math.Ceiling(2.0 * Math.PI / angleTolerance));

            var theta = new double[count];
            var rho = new double[count];
            var valid = new bool[count];
            for (int i = 0; i < count; i++)
            {
                double dx = lines[i].X2 - lines[i].X1;
                double dy = lines[i].Y2 - lines[i].Y1;
                double length = Math.Sqrt(dx * dx + dy * dy);
                if (length < 1e-9)
                    continue;

                theta[i] = Mod(Math.Atan2(dy, dx), 2.0 * Math.PI);
                rho[i] = -lines[i].X1 * Math.Sin(theta[i]) + lines[i].Y1 * Math.Cos(theta[i]);
                valid[i] = true;
            }

            // 每条线按两个相反方向各插一次，避免方向在 0/π 边界处的 ρ 符号跳变漏配。
            var grid = new Dictionary<(int Angle, int Rho), List<int>>();
            for (int i = 0; i < count; i++)
            {
                if (!valid[i])
                    continue;

                AddToMergeGrid(grid, angleBins, theta[i], rho[i], rhoBinSize, i);
                AddToMergeGrid(grid, angleBins, theta[i] + Math.PI, -rho[i], rhoBinSize, i);
            }

            int[] parent = new int[count];
            int[] size = new int[count];
            for (int i = 0; i < count; i++)
            {
                parent[i] = i;
                size[i] = 1;
            }

            for (int i = 0; i < count; i++)
            {
                if (!valid[i])
                    continue;

                int angleBin = AngleBin(theta[i], angleBins);
                int rhoBin = RhoBin(rho[i], rhoBinSize);
                var seen = new HashSet<int>();
                for (int da = -1; da <= 1; da++)
                {
                    int neighborAngle = (angleBin + da) % angleBins;
                    if (neighborAngle < 0)
                        neighborAngle += angleBins;

                    for (int dr = -1; dr <= 1; dr++)
                    {
                        if (!grid.TryGetValue((neighborAngle, rhoBin + dr), out var bucket))
                            continue;

                        foreach (int j in bucket)
                        {
                            if (j <= i || !valid[j] || !seen.Add(j))
                                continue;
                            if (Find(parent, i) == Find(parent, j))
                                continue;
                            if (CanMerge(lines[i], lines[j], angleTolerance, normalTolerance, gap))
                                Union(parent, size, i, j);
                        }
                    }
                }
            }

            var groups = new Dictionary<int, List<int>>();
            for (int i = 0; i < count; i++)
            {
                if (!valid[i])
                    continue;

                int root = Find(parent, i);
                if (!groups.TryGetValue(root, out var group))
                {
                    group = new List<int>();
                    groups[root] = group;
                }
                group.Add(i);
            }

            var merged = new List<DeepLsdLine>(groups.Count + 1);
            foreach (var group in groups.Values)
            {
                if (group.Count == 1)
                {
                    merged.Add(lines[group[0]]);
                    continue;
                }

                // 并查集是单链接：先拟合，再踢掉偏离拟合直线的成员，避免弯折/搭桥误并。
                List<int> kept = FilterMergeGroup(lines, group, angleTolerance, normalTolerance, gap);
                if (kept.Count < 2)
                {
                    foreach (int index in group)
                        merged.Add(lines[index]);
                }
                else
                {
                    merged.Add(MergeGroup(lines, kept));
                    if (kept.Count != group.Count)
                    {
                        var keptSet = new HashSet<int>(kept);
                        foreach (int index in group)
                        {
                            if (!keptSet.Contains(index))
                                merged.Add(lines[index]);
                        }
                    }
                }
            }

            for (int i = 0; i < count; i++)
            {
                if (!valid[i])
                    merged.Add(lines[i]);
            }

            return merged;
        }

        /// <summary>
        /// 对并查集分组做拟合后校验：角度、法向距离、沿线最大间隙都必须满足容差。
        /// </summary>
        private static List<int> FilterMergeGroup(
            List<DeepLsdLine> lines,
            List<int> group,
            double angleTolerance,
            double normalTolerance,
            double gap)
        {
            DeepLsdLine fitted = MergeGroup(lines, group);
            double fdx = fitted.X2 - fitted.X1;
            double fdy = fitted.Y2 - fitted.Y1;
            double flen = Math.Sqrt(fdx * fdx + fdy * fdy);
            if (flen < 1e-6)
                return new List<int>();

            double dirX = fdx / flen;
            double dirY = fdy / flen;
            double normalX = -dirY;
            double normalY = dirX;
            double fittedAngle = Math.Atan2(fdy, fdx);

            var kept = new List<int>(group.Count);
            var projections = new List<(double Min, double Max)>(group.Count);
            foreach (int index in group)
            {
                DeepLsdLine line = lines[index];
                double dx = line.X2 - line.X1;
                double dy = line.Y2 - line.Y1;
                double length = Math.Sqrt(dx * dx + dy * dy);
                if (length < 1e-6)
                    continue;

                double angleDifference = Math.Abs(Math.Atan2(dy, dx) - fittedAngle) % Math.PI;
                if (angleDifference > Math.PI / 2.0)
                    angleDifference = Math.PI - angleDifference;
                if (angleDifference > angleTolerance)
                    continue;

                double d1 = Math.Abs((line.X1 - fitted.X1) * normalX + (line.Y1 - fitted.Y1) * normalY);
                double d2 = Math.Abs((line.X2 - fitted.X1) * normalX + (line.Y2 - fitted.Y1) * normalY);
                if (d1 > normalTolerance || d2 > normalTolerance)
                    continue;

                double t1 = (line.X1 - fitted.X1) * dirX + (line.Y1 - fitted.Y1) * dirY;
                double t2 = (line.X2 - fitted.X1) * dirX + (line.Y2 - fitted.Y1) * dirY;
                kept.Add(index);
                projections.Add((Math.Min(t1, t2), Math.Max(t1, t2)));
            }

            if (kept.Count < 2)
                return kept;

            // 沿线按投影排序后，相邻段间隙不得超过 gap。
            projections.Sort((a, b) => a.Min.CompareTo(b.Min));
            double coverEnd = projections[0].Max;
            for (int i = 1; i < projections.Count; i++)
            {
                if (projections[i].Min > coverEnd + gap)
                    return new List<int>();
                if (projections[i].Max > coverEnd)
                    coverEnd = projections[i].Max;
            }

            return kept;
        }

        private static void AddToMergeGrid(
            Dictionary<(int Angle, int Rho), List<int>> grid,
            int angleBins,
            double theta,
            double rho,
            double rhoBinSize,
            int index)
        {
            int angleBin = AngleBin(theta, angleBins);
            int rhoBin = RhoBin(rho, rhoBinSize);
            var key = (angleBin, rhoBin);
            if (!grid.TryGetValue(key, out var bucket))
            {
                bucket = new List<int>();
                grid[key] = bucket;
            }
            bucket.Add(index);
        }

        private static int AngleBin(double theta, int angleBins)
        {
            double normalized = Mod(theta, 2.0 * Math.PI);
            int bin = (int)(normalized / (2.0 * Math.PI) * angleBins);
            if (bin < 0)
                return 0;
            return bin >= angleBins ? 0 : bin;
        }

        private static int RhoBin(double rho, double rhoBinSize)
        {
            return (int)Math.Floor(rho / rhoBinSize);
        }

        private static int Find(int[] parent, int index)
        {
            while (parent[index] != index)
            {
                parent[index] = parent[parent[index]];
                index = parent[index];
            }
            return index;
        }

        private static void Union(int[] parent, int[] size, int a, int b)
        {
            int rootA = Find(parent, a);
            int rootB = Find(parent, b);
            if (rootA == rootB)
                return;

            if (size[rootA] < size[rootB])
            {
                int swap = rootA;
                rootA = rootB;
                rootB = swap;
            }

            parent[rootB] = rootA;
            size[rootA] += size[rootB];
        }

        private static bool CanMerge(
            DeepLsdLine a,
            DeepLsdLine b,
            double angleTolerance,
            double normalTolerance,
            double gap)
        {
            double dxA = a.X2 - a.X1;
            double dyA = a.Y2 - a.Y1;
            double lengthA = Math.Sqrt(dxA * dxA + dyA * dyA);
            double dxB = b.X2 - b.X1;
            double dyB = b.Y2 - b.Y1;
            double lengthB = Math.Sqrt(dxB * dxB + dyB * dyB);
            if (lengthA < 1e-6 || lengthB < 1e-6)
                return false;

            double angleDifference = Math.Abs(Math.Atan2(dyA, dxA) - Math.Atan2(dyB, dxB)) % Math.PI;
            if (angleDifference > Math.PI / 2.0)
                angleDifference = Math.PI - angleDifference;
            if (angleDifference > angleTolerance)
                return false;

            double normalX = -dyA / lengthA;
            double normalY = dxA / lengthA;
            double distanceB1 = Math.Abs((b.X1 - a.X1) * normalX + (b.Y1 - a.Y1) * normalY);
            double distanceB2 = Math.Abs((b.X2 - a.X1) * normalX + (b.Y2 - a.Y1) * normalY);
            if (distanceB1 > normalTolerance || distanceB2 > normalTolerance)
                return false;

            double directionX = dxA / lengthA;
            double directionY = dyA / lengthA;
            double b1 = (b.X1 - a.X1) * directionX + (b.Y1 - a.Y1) * directionY;
            double b2 = (b.X2 - a.X1) * directionX + (b.Y2 - a.Y1) * directionY;
            double bMin = Math.Min(b1, b2);
            double bMax = Math.Max(b1, b2);
            return bMin <= lengthA + gap && bMax >= -gap;
        }

        /// <summary>
        /// 一个合并组拟合一条直线：用长度加权平均方向，长度加权中点确定位置，
        /// 再把组内所有端点投影到该直线上取极值。避免贪心端点拼接产生的折角。
        /// </summary>
        private static DeepLsdLine MergeGroup(List<DeepLsdLine> lines, List<int> indices)
        {
            double weightSum = 0;
            double centerX = 0;
            double centerY = 0;
            double sumCos2 = 0;
            double sumSin2 = 0;
            double widthSum = 0;
            double precision = 0;
            double nfa = double.MinValue;
            int lineId = int.MaxValue;
            int count = 0;

            foreach (int index in indices)
            {
                DeepLsdLine line = lines[index];
                double dx = line.X2 - line.X1;
                double dy = line.Y2 - line.Y1;
                double length = Math.Sqrt(dx * dx + dy * dy);
                if (length < 1e-9)
                    continue;

                double weight = length;
                weightSum += weight;
                centerX += line.MidX * weight;
                centerY += line.MidY * weight;

                // 用双角表示平均无向方向，避免 0/180 或 ±90 附近方向相消。
                double theta = Math.Atan2(dy, dx);
                sumCos2 += Math.Cos(2.0 * theta) * weight;
                sumSin2 += Math.Sin(2.0 * theta) * weight;
                widthSum += line.Width;
                precision = Math.Max(precision, line.Precision);
                nfa = Math.Max(nfa, line.NegLogNfa);
                lineId = Math.Min(lineId, line.LineId);
                count++;
            }

            if (weightSum < 1e-9 || count == 0)
                return lines[indices[0]];

            centerX /= weightSum;
            centerY /= weightSum;
            double directionLength = Math.Sqrt(sumCos2 * sumCos2 + sumSin2 * sumSin2);
            double directionX;
            double directionY;
            if (directionLength < 1e-9)
            {
                directionX = 1;
                directionY = 0;
            }
            else
            {
                double averageTheta = 0.5 * Math.Atan2(sumSin2, sumCos2);
                directionX = Math.Cos(averageTheta);
                directionY = Math.Sin(averageTheta);
            }

            double minProjection = double.MaxValue;
            double maxProjection = double.MinValue;
            foreach (int index in indices)
            {
                DeepLsdLine line = lines[index];
                double t1 = (line.X1 - centerX) * directionX + (line.Y1 - centerY) * directionY;
                double t2 = (line.X2 - centerX) * directionX + (line.Y2 - centerY) * directionY;
                minProjection = Math.Min(minProjection, Math.Min(t1, t2));
                maxProjection = Math.Max(maxProjection, Math.Max(t1, t2));
            }

            return new DeepLsdLine
            {
                LineId = lineId,
                X1 = centerX + minProjection * directionX,
                Y1 = centerY + minProjection * directionY,
                X2 = centerX + maxProjection * directionX,
                Y2 = centerY + maxProjection * directionY,
                Width = widthSum / count,
                Precision = precision,
                NegLogNfa = nfa,
                GroupId = -1
            };
        }

        /// <summary>
        /// 基于 RANSAC 的灭点估计与方向分组。
        /// 每个线段只归属于第一个满足容差的灭点组。
        /// </summary>
        private static void GroupByVanishingPoint(List<DeepLsdLine> lines, double tolerancePx)
        {
            if (tolerancePx <= 0)
                tolerancePx = 2.0;

            var remaining = new List<int>(Enumerable.Range(0, lines.Count));
            int groupId = 0;
            var random = new Random(12345);
            int maxGroups = 3;

            while (remaining.Count >= 3 && groupId < maxGroups)
            {
                int bestInlierCount = 0;
                double bestVx = 0, bestVy = 0;
                var bestInliers = new List<int>();

                for (int iteration = 0; iteration < 200; iteration++)
                {
                    int indexA = remaining[random.Next(remaining.Count)];
                    int indexB = remaining[random.Next(remaining.Count)];
                    if (indexA == indexB)
                        continue;

                    if (!TryIntersect(lines[indexA], lines[indexB], out double vx, out double vy))
                        continue;

                    var inliers = new List<int>();
                    foreach (int index in remaining)
                    {
                        if (DistanceToLine(vx, vy, lines[index]) <= tolerancePx)
                            inliers.Add(index);
                    }

                    if (inliers.Count > bestInlierCount)
                    {
                        bestInlierCount = inliers.Count;
                        bestVx = vx;
                        bestVy = vy;
                        bestInliers = inliers;
                    }
                }

                if (bestInlierCount < 3)
                    break;

                foreach (int index in bestInliers)
                {
                    lines[index].GroupId = groupId;
                    remaining.Remove(index);
                }
                groupId++;
            }
        }

        private static bool TryIntersect(DeepLsdLine a, DeepLsdLine b, out double x, out double y)
        {
            x = 0;
            y = 0;

            double ax = a.X2 - a.X1;
            double ay = a.Y2 - a.Y1;
            double bx = b.X2 - b.X1;
            double by = b.Y2 - b.Y1;
            double denominator = ax * by - ay * bx;

            if (Math.Abs(denominator) < 1e-9)
                return false;

            double t = ((b.X1 - a.X1) * by - (b.Y1 - a.Y1) * bx) / denominator;
            x = a.X1 + t * ax;
            y = a.Y1 + t * ay;
            return true;
        }

        private static double DistanceToLine(double x, double y, DeepLsdLine line)
        {
            double dx = line.X2 - line.X1;
            double dy = line.Y2 - line.Y1;
            double length = Math.Sqrt(dx * dx + dy * dy);
            if (length < 1e-9)
                return double.MaxValue;

            return Math.Abs((x - line.X1) * dy - (y - line.Y1) * dx) / length;
        }
    }
}