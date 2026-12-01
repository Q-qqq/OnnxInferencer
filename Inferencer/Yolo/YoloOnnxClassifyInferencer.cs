using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace OnnxEngine
{
    /// <summary>
    /// YOLO ONNX 分类推理器。
    /// 支持 YOLOv8-cls/YOLO11-cls 等图像分类模型的 ONNX 推理。
    /// 前处理由 <see cref="PreprocessType"/> 选择：
    /// <see cref="ClassifyPreprocessType.CenterCrop"/> 对齐 Ultralytics <c>classify_transforms</c>
    /// （正方形输入按短边缩放到 imgsz 后中心裁剪，非正方形输入直接缩放到 (h, w)）；
    /// <see cref="ClassifyPreprocessType.LetterBox"/> 对齐 OpenLY <c>ClassifyLetterBox</c>（auto=false，
    /// 等比缩放后 114 灰边居中填充）。数值都是 BGR→RGB 后除以 255（mean=0、std=1）。
    /// 后处理解析单一输出 [B, num_classes]，返回按得分降序排列的类别得分列表。
    /// </summary>
    public class YoloOnnxClassifyInferencer : AIOnnxInferenceBase
    {
        /// <summary>日志前缀</summary>
        protected override string LogPrefix => "YOLO Classify ONNX";

        /// <summary>
        /// 分类预处理类型。默认中心裁剪，与旧版行为一致；
        /// 每次推理前由工具按配置写入，不需要重新加载模型。
        /// </summary>
        public ClassifyPreprocessType PreprocessType { get; set; } = ClassifyPreprocessType.CenterCrop;

        /// <summary>
        /// 中心裁剪前的补边缓冲。仅当缩放结果小于裁剪尺寸时使用（torchvision CenterCrop 先补 0）。
        /// </summary>
        private readonly List<Mat> _cropPadBufs = new();

        /// <summary>
        /// 运行 YOLO 图像分类批量推理，返回按输入顺序对齐的逐图得分列表
        /// （单图推理时传入单元素列表，返回的列表含 1 个元素）。
        /// 内部按 <see cref="PreprocessType"/> 做前处理再推理。输入图像不会被修改。
        /// </summary>
        /// <param name="inputMats">原始输入图像列表</param>
        /// <param name="ct">取消令牌</param>
        public List<List<Detection>> Run(List<Mat> inputMats, CancellationToken ct)
        {
            return RunOnnx(inputMats, ct);
        }

        /// <summary>
        /// 分类输入尺寸固定为模型导出尺寸（动态轴时用 metadata imgsz，缺省 224）。
        /// 与检测不同，不按各图 LetterBox 的最大宽高对齐。
        /// </summary>
        protected override void ResolveCommonInputSize(List<Mat> inputMats, out int commonW, out int commonH)
        {
            if (_modelInputWidth > 0 && _modelInputHeight > 0)
            {
                commonW = _modelInputWidth;
                commonH = _modelInputHeight;
                return;
            }

            var imgsz = _modelMetadata?.Imgsz;
            if (imgsz != null && imgsz.Length >= 2 && imgsz[0] > 0 && imgsz[1] > 0)
            {
                commonH = imgsz[0];
                commonW = imgsz[1];
                return;
            }

            if (imgsz != null && imgsz.Length >= 1 && imgsz[0] > 0)
            {
                commonW = commonH = imgsz[0];
                return;
            }

            commonW = 224;
            commonH = 224;
        }

        /// <summary>
        /// <see cref="ClassifyPreprocessType.LetterBox"/> 走居中 LetterBox（OpenLY ClassifyLetterBox，auto=false）。
        /// <see cref="ClassifyPreprocessType.CenterCrop"/> 对齐 Ultralytics <c>classify_transforms</c> / torchvision：
        /// 正方形目标时 <c>Resize(int)</c> 把短边缩到目标边长（长边 <c>int(size * long / short)</c>，向零截断），
        /// 再 <c>CenterCrop</c>；非正方形目标时直接缩放到 (h, w)。插值为双线性。
        /// 缩放结果任一边小于裁剪尺寸时，先按 torchvision 的左右/上下拆分补 0，再裁剪。
        /// </summary>
        protected override LetterBoxParams FitToInput(Mat src, int targetWidth, int targetHeight, int index, out Mat result)
        {
            if (PreprocessType == ClassifyPreprocessType.LetterBox)
                return LetterBoxIntoBuffers(src, targetWidth, targetHeight, index, out result, center: true);

            int imh = src.Height;
            int imw = src.Width;
            int resizedW;
            int resizedH;

            if (targetWidth == targetHeight)
            {
                int size = targetWidth;
                if (imw <= imh)
                {
                    resizedW = size;
                    resizedH = imw > 0 ? (int)((double)size * imh / imw) : size;
                }
                else
                {
                    resizedH = size;
                    resizedW = imh > 0 ? (int)((double)size * imw / imh) : size;
                }
            }
            else
            {
                resizedW = targetWidth;
                resizedH = targetHeight;
            }

            Mat resized = (resizedW == imw && resizedH == imh)
                ? src
                : GetOrCreateBuf(_lbResizeBufs, index, resizedH, resizedW, src.Type());
            if (!ReferenceEquals(resized, src))
                Cv2.Resize(src, resized, new Size(resizedW, resizedH), 0, 0, InterpolationFlags.Linear);

            // torchvision.transforms.functional.center_crop：小于输出的边先补 0（左/上用 //2，右/下用 (diff+1)//2）
            int padLeft = targetWidth > resizedW ? (targetWidth - resizedW) / 2 : 0;
            int padRight = targetWidth > resizedW ? (targetWidth - resizedW + 1) / 2 : 0;
            int padTop = targetHeight > resizedH ? (targetHeight - resizedH) / 2 : 0;
            int padBottom = targetHeight > resizedH ? (targetHeight - resizedH + 1) / 2 : 0;

            Mat cropSource = resized;
            int sourceW = resizedW;
            int sourceH = resizedH;
            if (padLeft > 0 || padRight > 0 || padTop > 0 || padBottom > 0)
            {
                sourceW = resizedW + padLeft + padRight;
                sourceH = resizedH + padTop + padBottom;
                cropSource = GetOrCreateBuf(_cropPadBufs, index, sourceH, sourceW, src.Type());
                Cv2.CopyMakeBorder(resized, cropSource, padTop, padBottom, padLeft, padRight,
                    BorderTypes.Constant, Scalar.All(0));
            }

            // int(round((src - crop) / 2))，round 为银行家舍入，与 Python 3 round 一致
            int cropLeft = (int)Math.Round((sourceW - targetWidth) / 2.0, MidpointRounding.ToEven);
            int cropTop = (int)Math.Round((sourceH - targetHeight) / 2.0, MidpointRounding.ToEven);

            var finalBuf = GetOrCreateBuf(_lbFinalBufs, index, targetHeight, targetWidth, src.Type());
            using (var roi = new Mat(cropSource, new Rect(cropLeft, cropTop, targetWidth, targetHeight)))
                roi.CopyTo(finalBuf);

            result = finalBuf;
            double ratioW = imw > 0 ? (double)resizedW / imw : 1.0;
            double ratioH = imh > 0 ? (double)resizedH / imh : 1.0;
            return new LetterBoxParams
            {
                OrigShape = (imh, imw),
                NewShape = (targetHeight, targetWidth),
                Ratio = (ratioW, ratioH),
                NewUnpad = (resizedW, resizedH),
                Top = cropTop,
                Bottom = sourceH - cropTop - targetHeight,
                Left = cropLeft,
                Right = sourceW - cropLeft - targetWidth
            };
        }

        public override void Dispose()
        {
            foreach (var mat in _cropPadBufs)
                mat?.Dispose();
            _cropPadBufs.Clear();
            base.Dispose();
        }

        /// <summary>
        /// 后处理：分类模型单一输出 [B, num_classes]（或 [num_classes]），
        /// 按 batchIndex 切片取该图得分向量，按得分降序返回。
        /// fp16 模型输出已由基类在 batch 级转换为 float。
        /// 分类无附加列，忽略 extraCount；分类结果无灰度统计，不使用 sourceImage。
        /// </summary>
        protected override List<Detection> PostProcess(
            IReadOnlyList<DenseTensor<float>> outputs,
            LetterBoxParams lbParams,
            int batchIndex,
            Mat sourceImage,
            int extraCount)
        {
            if (outputs.Count == 0)
                return new List<Detection>();

            var output = outputs[0];
            var data = output.Buffer.Span;

            // [B, C]：该图得分向量从 batchIndex*C 开始；维度不足 2 时回退全量（旧模型兼容）
            int numClasses = output.Dimensions.Length >= 2 ? output.Dimensions[1] : data.Length;
            int offset = batchIndex * numClasses;
            if (offset >= data.Length)
                return new List<Detection>();

            int count = Math.Min(numClasses, data.Length - offset);
            var scores = new List<Detection>(count);
            for (int i = 0; i < count; i++)
                scores.Add(new Detection { ClassId = i, ClassName = GetClassName(i), Confidence = data[offset + i] });

            // 按得分降序，调用方直接取 scores[0] 即为最高分预测
            scores.Sort((a, b) => b.Confidence.CompareTo(a.Confidence));
            return scores;
        }

        /// <summary>
        /// 优先使用模型元数据 names 映射类别名（Ultralytics 导出），否则使用类别 ID 字符串。
        /// </summary>
        private string GetClassName(int classId)
        {
            if (_modelMetadata?.Names != null && _modelMetadata.Names.TryGetValue(classId, out var name))
                return name;
            return classId.ToString();
        }
    }
}
