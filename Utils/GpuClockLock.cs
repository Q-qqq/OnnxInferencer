using System;
using System.ComponentModel;

namespace OnnxEngine
{
    /// <summary>
    /// GPU 图形频率锁定（nvidia-smi -lgc）：消除空闲降频后首次推理的升频爬坡延迟
    /// （空闲时 GPU 降频，首次推理需数百 ms 爬回 boost 频率）。
    /// 由宿主在启动时按配置调用 <see cref="EnsureLocked"/>，软件退出时调用 <see cref="Release"/> 恢复默认频率。
    /// 仅影响 NVIDIA GPU；nvidia-smi 不可用、权限不足或非 NVIDIA 环境时静默跳过 / 仅记录 Warn，不影响推理。
    /// </summary>
    public static class GpuClockLock
    {
        // 串行化锁定/恢复：避免启动、设置变更、退出流程并发执行两次 nvidia-smi
        private static readonly object _sync = new object();

        /// <summary>
        /// 本进程是否成功锁定过。只有锁过才需要在退出时恢复，
        /// 避免把其他程序（或运维手工）设置的频率也一起恢复掉。
        /// </summary>
        private static bool _appliedByUs;

        /// <summary>本机 NVIDIA GPU 可用性探测结果缓存（null = 尚未探测）。</summary>
        private static bool? _available;

        /// <summary>
        /// 本机是否存在可用的 NVIDIA GPU（nvidia-smi 可执行且能查询到 device 0）。
        /// 结果进程内缓存；供 UI 决定锁频开关是否可用。内部捕获异常，绝不抛出。
        /// </summary>
        public static bool IsAvailable()
        {
            lock (_sync)
            {
                if (_available.HasValue)
                    return _available.Value;

                try
                {
                    var query = RunNvidiaSmi("-i 0 --query-gpu=name --format=csv,noheader", out int exitCode, out _);
                    _available = exitCode == 0 && !string.IsNullOrWhiteSpace(query);
                }
                catch (Exception)
                {
                    _available = false;
                }
                return _available.Value;
            }
        }

        /// <summary>
        /// 锁定 GPU 图形频率到最大值（幂等）。已由本进程锁定时直接返回；
        /// 当前频率已接近最大值（可能被其他程序锁定）时不认领，退出时也不会恢复。
        /// 内部全量捕获异常，绝不抛出。
        /// </summary>
        public static void EnsureLocked()
        {
            lock (_sync)
            {
                if (_appliedByUs)
                    return;

                try
                {
                    // 1. 查询当前与最大图形频率（csv,noheader 输出形如 "1155 MHz, 2100 MHz"）。
                    //    -i 0：多卡机器只查询/锁定 ORT 实际使用的 device 0，避免与其它 GPU 的最大频率混用
                    var query = RunNvidiaSmi(
                        "-i 0 --query-gpu=clocks.current.graphics,clocks.max.graphics --format=csv,noheader",
                        out _, out _);
                    if (string.IsNullOrWhiteSpace(query))
                        return; // 无 nvidia-smi / 非 NVIDIA 环境，静默跳过

                    var parts = query.Trim().Split(',');
                    if (parts.Length < 2)
                        return;
                    double current = ParseClockMhz(parts[0]);
                    double max = ParseClockMhz(parts[1]);
                    if (current <= 0 || max <= 0)
                        return;

                    // 查询成功说明本机有可用的 NVIDIA GPU，顺带填充可用性缓存
                    _available = true;

                    // 2. 已锁定（当前频率接近最大值）时跳过，避免重复设置；
                    //    此时不是本进程设置的，退出时也不能恢复
                    if (current >= max * 0.98)
                        return;

                    // 3. 锁定到最大频率。注意：-lgc 成功时确认消息也写入 stderr
                    //   （"GPU clocks set to ..."），成败必须用进程退出码判定，不能看 stderr 是否有内容
                    var error = RunNvidiaSmi($"-i 0 -lgc {(int)max}", out int exitCode, out _);
                    if (exitCode == 0)
                    {
                        _appliedByUs = true;
                        OnnxLog.Info($"GPU 图形频率已锁定到 {(int)max} MHz（消除首帧推理升频延迟）");
                    }
                    else
                    {
                        OnnxLog.Warn($"锁定 GPU 频率未生效: {error}");
                    }
                }
                catch (Exception ex)
                {
                    OnnxLog.Warn($"锁定 GPU 频率失败（不影响运行）: {ex.Message}");
                }
            }
        }

        /// <summary>
        /// 恢复 GPU 默认图形频率（nvidia-smi -rgc，幂等）；
        /// 内部全量捕获异常，绝不抛出。
        /// </summary>
        /// <param name="force">
        /// true 时即使本进程未锁定过也强制执行 -rgc，用于清理上次异常退出（崩溃/强杀）
        /// 遗留的满频状态——此时无法区分满频是其他程序设置还是本软件残留，
        /// 由调用方（配置开关）明确授权；
        /// false 时仅恢复本进程锁定过的频率，避免恢复其他程序有意设置的频率。
        /// </param>
        public static void Release(bool force = false)
        {
            lock (_sync)
            {
                bool appliedByUs = _appliedByUs;
                _appliedByUs = false;

                if (!appliedByUs && !force)
                    return;

                try
                {
                    var error = RunNvidiaSmi("-i 0 -rgc", out int exitCode, out _);
                    if (exitCode == 0)
                    {
                        OnnxLog.Info(appliedByUs
                            ? "GPU 图形频率已恢复默认"
                            : "GPU 图形频率已按配置恢复默认（清理可能的异常退出残留）");
                    }
                    else if (!string.IsNullOrEmpty(error))
                    {
                        OnnxLog.Warn($"恢复 GPU 频率未生效: {error}");
                    }
                    // error 为空且非 0：多半是没有 nvidia-smi / 进程启动失败，静默跳过
                }
                catch (Exception ex)
                {
                    OnnxLog.Warn($"恢复 GPU 频率失败: {ex.Message}");
                }
            }
        }

        /// <summary>从 "1155 MHz" 形式的字符串中提取数值（兼容 csv 输出的单位后缀）。</summary>
        private static double ParseClockMhz(string raw)
        {
            var tokens = raw.Trim().Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            return tokens.Length > 0 && double.TryParse(tokens[0], out double value) ? value : 0;
        }

        /// <summary>
        /// 执行 nvidia-smi 并返回 stdout 内容（查询类命令的输出在 stdout），
        /// stderr 内容与进程退出码通过 out 参数带出，5 秒超时防卡死。
        /// 未安装 nvidia-smi（非 NVIDIA 环境 / 不在 PATH）时返回 null，不抛异常。
        /// </summary>
        /// <param name="exitCode">进程退出码（判定成败的可靠依据：-lgc 成功时确认消息也写入 stderr）</param>
        /// <param name="stderrText">stderr 完整内容（失败详情 / 成功确认消息）</param>
        private static string RunNvidiaSmi(string args, out int exitCode, out string stderrText)
        {
            exitCode = -1;
            stderrText = null;
            var psi = new System.Diagnostics.ProcessStartInfo("nvidia-smi", args)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            System.Diagnostics.Process proc;
            try
            {
                proc = System.Diagnostics.Process.Start(psi);
            }
            catch (Win32Exception)
            {
                // 未安装 nvidia-smi（非 NVIDIA 环境）：锁频是可选优化，静默跳过
                return null;
            }
            if (proc == null)
                return null;

            using (proc)
            {
                if (!proc.WaitForExit(5000))
                {
                    try { proc.Kill(); } catch { }
                    return null;
                }
                exitCode = proc.ExitCode;
                stderrText = proc.StandardError.ReadToEnd().Trim();
                return proc.StandardOutput.ReadToEnd().Trim();
            }
        }
    }
}
