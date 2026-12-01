using System.Collections.Generic;

namespace OnnxEngine
{
    /// <summary>
    /// ONNX 模型元数据解析结果：输入/输出张量信息 + 自动识别的输入布局和尺寸。
    /// </summary>
    public class OnnxModelMetadata
    {
        /// <summary>输入张量元数据列表</summary>
        public List<OnnxTensorInfo> InputInfo { get; set; }

        /// <summary>输出张量元数据列表</summary>
        public List<OnnxTensorInfo> OutputInfo { get; set; }

        /// <summary>输入布局模式（NHWC / NCHW）</summary>
        public InputMode InputMode { get; set; }

        /// <summary>
        /// 输入维度是否为动态（含 -1/0）。true 时输入尺寸按图像自适应
        /// （以 imgsz 为上限、padding 补齐到 stride 倍数）。
        /// </summary>
        public bool IsDynamic { get; set; }

        /// <summary>模型输入宽度</summary>
        public int InputWidth { get; set; }

        /// <summary>模型输入高度</summary>
        public int InputHeight { get; set; }

        /// <summary>模型输入通道数</summary>
        public int InputChannels { get; set; }

        /// <summary>第一个输入节点名称</summary>
        public string InputNodeName { get; set; }

        // === 以下为 Ultralytics/YOLO 导出的附加 metadata_props（缺失时使用默认值）===

        /// <summary>模型任务类型（detect/segment/pose/classify）</summary>
        public string Task { get; set; }

        /// <summary>模型头类型（如 Segment/Detect）</summary>
        public string Head { get; set; }

        /// <summary>模型步长（LetterBox auto 最小矩形模式使用）</summary>
        public int Stride { get; set; }

        /// <summary>导出时的 batch 大小</summary>
        public int Batch { get; set; }

        /// <summary>模型输入尺寸（Ultralytics imgsz，如 [640, 640]）</summary>
        public int[] Imgsz { get; set; }

        /// <summary>模型输入通道数</summary>
        public int Channels { get; set; }

        /// <summary>是否端到端模型（内置 NMS，无需外部后处理 NMS）</summary>
        public bool End2End { get; set; }

        /// <summary>
        /// 导出参数 nms=true：ONNX 图已内置 NMS，输出为已过滤结果
        /// （[1, max_det, 4+1+1+mc]，每行 [x1, y1, x2, y2, score, class_id, mask_coeffs...]，
        ///   bbox 为 xyxy 形式），无需外部 NMS。
        /// </summary>
        public bool Nms { get; set; }

        /// <summary>类别 ID → 名称映射（Ultralytics names）</summary>
        public Dictionary<int, string> Names { get; set; }

        /// <summary>关键点形状（pose 模型，如 [17, 3]）</summary>
        public int[] KptShape { get; set; }

        /// <summary>导出参数原始 JSON（Ultralytics 过滤后的 args）</summary>
        public string RawArgs { get; set; }

        /// <summary>
        /// 导出时写入的在线切片开关（OpenLY <c>slice</c>）。
        /// true 且调用方未传 <see cref="SliceOptions"/> 时，引擎用下方 slice_* 参数自动切片。
        /// </summary>
        public bool Slice { get; set; }

        /// <summary>切片宽度（metadata <c>slice_w</c>）</summary>
        public int SliceW { get; set; }

        /// <summary>切片高度（metadata <c>slice_h</c>）</summary>
        public int SliceH { get; set; }

        /// <summary>水平重叠比例（metadata <c>slice_overlap_w_r</c>）</summary>
        public float SliceOverlapWR { get; set; } = 0.25f;

        /// <summary>垂直重叠比例（metadata <c>slice_overlap_h_r</c>）</summary>
        public float SliceOverlapHR { get; set; } = 0.25f;

        /// <summary>切片阶段分数阈值（metadata <c>slice_conf</c>）</summary>
        public float SliceConf { get; set; } = 0.01f;

        /// <summary>Greedy-NMM 匹配度量（metadata <c>slice_match_metric</c>，IOS/IOU）</summary>
        public string SliceMatchMetric { get; set; } = "IOS";

        /// <summary>Greedy-NMM 匹配阈值（metadata <c>slice_match_threshold</c>）</summary>
        public float SliceMatchThreshold { get; set; } = 0.5f;

        /// <summary>未解析的原始 metadata_props 全量字典（键为属性名，值为原始字符串）</summary>
        public Dictionary<string, string> RawMetadata { get; set; }

        /// <summary>
        /// 附加 metadata_props 解析结果字典。键为属性名（task/stride/imgsz/names 等），
        /// 已知字段为强类型值（int/int[]/bool/Dictionary 等），其余字段为原始字符串。
        /// </summary>
        public Dictionary<string, object> ExtraParams { get; set; }
    }
}
