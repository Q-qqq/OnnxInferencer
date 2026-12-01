using System.Collections.Generic;

namespace OnnxEngine
{
    /// <summary>
    /// <see cref="DeepLsdFieldInferencer.DetectLines"/> 的返回值。
    /// </summary>
    public sealed class DeepLsdLineResult
    {
        /// <summary>检出的线段。失败时为空列表。</summary>
        public List<DeepLsdLine> Lines { get; set; } = new List<DeepLsdLine>();

        /// <summary>本次推理的线场，供调试图使用。</summary>
        public DeepLsdFieldMap FieldMap { get; set; }

        /// <summary>LSD 原始候选线段数量（过滤前，约为请求线数的 5 倍）。</summary>
        public int CandidateCount { get; set; }

        /// <summary>通过位置/灰度/极性/长度等筛选后的线段数量（按起始序号截取前）。</summary>
        public int FilteredCount { get; set; }

        /// <summary>失败原因。成功时为 null。</summary>
        public string Error { get; set; }

        /// <summary>场图与梯度整理耗时（毫秒）。</summary>
        public double FieldMs { get; set; }

        /// <summary>LSD 提线耗时（毫秒）。</summary>
        public double LsdMs { get; set; }
    }
}
