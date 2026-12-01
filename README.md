# OnnxInferenceEngine

Windows 上的 ONNX 推理类库，面向工业视觉里的检测、分割、分类和线段提取。程序集名为 `BVSW.OnnxInferenceEngine`，命名空间为 `OnnxEngine`，目标框架是 **.NET Framework 4.8**。

推理基于 ONNX Runtime GPU（Windows）和 OpenCvSharp。请求 CUDA 时如果加载失败，会自动回退到 CPU。

## 环境

- Windows x64
- [.NET SDK](https://dotnet.microsoft.com/download) 或 Visual Studio 2022
- .NET Framework 4.8 目标包（开发机一般已随 Visual Studio 安装）
- 使用 CUDA 时需要 NVIDIA 显卡和对应驱动。没有可用 GPU 时走 CPU

x64 配置会把 `onnxruntime.dll`、CUDA Provider 和 OpenCvSharp 原生库复制到输出目录。日常编译请使用 **x64**。

## 编译

```powershell
dotnet build OnnxInferenceEngine.sln -c Release -p:Platform=x64
```

输出目录：`bin\x64\Release\`。其中包含类库、依赖程序集、`lsd_deeplsd.dll`，以及 `Models` 里的三个 onnx 文件。

NuGet 依赖在还原时从 nuget.org 下载，不需要单独准备 `packages` 目录。主要包：

| 包 | 版本 |
| --- | --- |
| Microsoft.ML.OnnxRuntime.Gpu.Windows | 1.26.0 |
| Microsoft.ML.OnnxRuntime.Managed | 1.26.0 |
| OpenCvSharp4 | 4.13.0.20260318 |
| OpenCvSharp4.runtime.win | 4.13.0.20260302 |
| Newtonsoft.Json | 13.0.4 |

## 能力

| 类 | 用途 | 入口 |
| --- | --- | --- |
| `YoloOnnxBboxInferencer` | 目标检测，也解析分割、姿态模型的框 | `Initialize` + `Run` |
| `YoloOnnxSegmentInferencer` | 实例分割，输出轮廓和几何指标 | `Initialize` + `Run` |
| `YoloOnnxSemanticInferencer` | 语义分割，按前景类提取轮廓 | `Initialize` + `Run` |
| `YoloOnnxClassifyInferencer` | 图像分类 | `Initialize` + `Run` |
| `DeepLsdFieldInferencer` | DeepLSD 线场，以及基于线场的线段 | `LoadModel` + `Infer` / `DetectLines` |
| `HawpInferencer` | HAWPv3 线段 | `LoadModel` + `DetectLines` |
| `TeedInferencer` | TEED 边缘，再经 LSD 提线 | `LoadModel` + `DetectLines` |

YOLO 模型由调用方提供。检测、实例分割和语义分割支持整图推理；传入 `SliceOptions`，或模型 metadata 中 `slice=true` 时，按 SAHI 方式切片后再合并。

仓库自带三个线检测模型，编译后会复制到输出目录根下：

- `deep_lsd_megadepth.onnx`
- `HAWPv3_dynamic.onnx`
- `teed_dynamic.onnx`

DeepLSD 提线依赖同目录下的 `lsd_deeplsd.dll`。

## 使用

引用 `BVSW.OnnxInferenceEngine.dll`，并保证输出目录里的 ONNX Runtime、OpenCvSharp 原生库和 `lsd_deeplsd.dll` 一起部署。日志默认丢弃，需要时设置 `OnnxLog.Sink`。

检测：

```csharp
OnnxLog.Sink = (level, message, ex) => Console.WriteLine($"{level}: {message}");

var inferencer = new YoloOnnxBboxInferencer();
try
{
    inferencer.Initialize(modelPath, Driver.CUDA, out string deviceInfo,
        warmUpWidth: 640, warmUpHeight: 640);

    using (var image = Cv2.ImRead(imagePath, ImreadModes.Color))
    {
        var batch = inferencer.Run(
            new List<Mat> { image },
            scoreThreshold: 0.25f,
            iouThreshold: 0.45f,
            CancellationToken.None);

        foreach (BboxDetection box in batch[0])
        {
            Console.WriteLine($"{box.ClassName} {box.Confidence:F2} ({box.X},{box.Y},{box.Width},{box.Height})");
        }
    }
}
finally
{
    inferencer.Dispose();
}
```

线段（DeepLSD，HAWP / TEED 的调用方式相同）：

```csharp
using (var inferencer = new DeepLsdFieldInferencer())
using (var gray = Cv2.ImRead(imagePath, ImreadModes.Grayscale))
{
    inferencer.LoadModel(
        "deep_lsd_megadepth.onnx",
        Driver.CUDA,
        inputWidth: 1024,
        inputHeight: 1024,
        warmUpWidth: gray.Width,
        warmUpHeight: gray.Height,
        out string deviceInfo);

    DeepLsdLineResult result = inferencer.DetectLines(
        gray, new DeepLsdLineOptions(), CancellationToken.None);
}
```

NVIDIA 机器上可以在进程启动时调用 `GpuClockLock.EnsureLocked()`，把 device 0 的图形频率锁在最大值，避免空闲降频后的首次推理爬坡。退出时调用 `GpuClockLock.Release()`。没有 `nvidia-smi` 或权限不足时会跳过，不影响推理。

## 目录

```
Contracts/          检测结果、切片参数、线段结果
Inferencer/Yolo/    检测、实例分割、语义分割、分类
Inferencer/EdgeLine DeepLSD、HAWP、TEED
Utils/              LetterBox、NMS、切片合并、日志、GPU 锁频
Models/             随仓库提供的线检测模型
DLL/                lsd_deeplsd.dll
```

## 第三方算法

线段模型与后处理移植自以下项目，许可证均为 MIT。版权声明与许可全文见仓库根目录的 `NOTICE`。

- DeepLSD（CVPR 2023）：https://github.com/cvg/DeepLSD
- HAWPv3：https://github.com/cherubicXN/hawp
- TEED：https://github.com/xavysp/TEED

`deep_lsd_megadepth.onnx`、`HAWPv3_dynamic.onnx`、`teed_dynamic.onnx` 与 `lsd_deeplsd.dll` 随上述项目的权重和实现提供。

检测、分割和分类的前后处理按 Ultralytics YOLO 的导出格式编写，切片合并按 SAHI 的方式实现。这两类模型由调用方提供，不包含在本仓库中。

- Ultralytics YOLO：https://github.com/ultralytics/ultralytics
- SAHI：https://github.com/obss/sahi
