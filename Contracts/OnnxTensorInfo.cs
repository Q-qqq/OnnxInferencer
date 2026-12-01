namespace OnnxEngine
{
    /// <summary>
    /// ONNX 张量元数据信息（用于 UI 显示）
    /// </summary>
    public class OnnxTensorInfo
    {
        public string Name { get; set; }
        public int[] Shape { get; set; }
        public string DataType { get; set; }
    }
}
