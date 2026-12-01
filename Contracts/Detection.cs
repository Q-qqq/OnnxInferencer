namespace OnnxEngine
{
    /// <summary>
    /// 检测结果基类：类别信息与置信度。
    /// </summary>
    public class Detection
    {
        /// <summary>类别 ID</summary>
        public int ClassId { get; set; }

        /// <summary>类别名称</summary>
        public string ClassName { get; set; }

        /// <summary>置信度分数</summary>
        public float Confidence { get; set; }
    }
}
