// Neptune: can a shader wait for a CPU write, with a time limit? For each host visible memory type: the CPU writes a flag 3 ms after the submit,
// and once never (the shader must stop at its limit of 20 ms). build: g++ -O2 wait.cpp -lvulkan -o ../raw/vk_wait ; run: vk_wait wait.spv
#include <vulkan/vulkan.hpp>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <immintrin.h>
#include <iterator>
#include <thread>
#include <vector>
using clk = std::chrono::steady_clock; static double us(clk::time_point a) { return std::chrono::duration<double, std::micro>(clk::now() - a).count(); }
int main(int c, char ** v) {
    const double lim = c > 2 ? atof(v[2]) : 20; // ms
    std::ifstream in(v[1], std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
    vk::ApplicationInfo ai("wait", 1, "", 1, VK_API_VERSION_1_2); auto inst = vk::createInstance({ {}, &ai }); auto pd = inst.enumeratePhysicalDevices()[0]; const double per = pd.getProperties().limits.timestampPeriod;
    printf("%s, %.2f ns per tick\n", pd.getProperties().deviceName.data(), per);
    auto qf = pd.getQueueFamilyProperties(); uint32_t q = 0; while (!(qf[q].queueFlags & vk::QueueFlagBits::eCompute) || (qf[q].queueFlags & vk::QueueFlagBits::eGraphics)) q++;
    float pr = 1; vk::DeviceQueueCreateInfo qi({}, q, 1, &pr); const char * ext[] = { VK_KHR_SHADER_CLOCK_EXTENSION_NAME, VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME };
    vk::PhysicalDeviceShaderClockFeaturesKHR fc(true, true); vk::PhysicalDeviceCoherentMemoryFeaturesAMD fm(true, &fc); vk::PhysicalDeviceVulkan12Features f12; f12.bufferDeviceAddress = true; f12.pNext = &fm; vk::PhysicalDeviceFeatures2 f2; f2.features.shaderInt64 = true; f2.pNext = &f12;
    vk::DeviceCreateInfo di({}, qi, {}, ext); di.pNext = &f2; auto d = pd.createDevice(di); auto Q = d.getQueue(q, 0); auto mp = pd.getMemoryProperties();
    vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, 32); auto pl = d.createPipelineLayout({ {}, {}, pcr }); auto sm = d.createShaderModule({ {}, code.size(), (const uint32_t *) code.data() });
    auto pipe = d.createComputePipeline({}, { {}, { {}, vk::ShaderStageFlagBits::eCompute, sm, "main" }, pl }).value; auto cp = d.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, q }); auto cb = d.allocateCommandBuffers({ cp, vk::CommandBufferLevel::ePrimary, 1 })[0];
    for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
        const auto fl = mp.memoryTypes[t].propertyFlags; if (!(fl & vk::MemoryPropertyFlagBits::eHostVisible)) continue;
        auto b = d.createBuffer({ {}, 4096, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress }); auto r = d.getBufferMemoryRequirements(b); if (!((r.memoryTypeBits >> t) & 1)) { printf("type %u: not for buffers\n", t); continue; }
        vk::MemoryAllocateFlagsInfo mf(vk::MemoryAllocateFlagBits::eDeviceAddress); vk::MemoryAllocateInfo mi(r.size, t); mi.pNext = &mf; auto m = d.allocateMemory(mi); d.bindBufferMemory(b, m, 0); auto a = d.getBufferAddress({ b }); auto * p = (volatile uint32_t *) d.mapMemory(m, 0, VK_WHOLE_SIZE);
        printf("type %u %s\n", t, vk::to_string(fl).c_str()); p[0] = 0;
        for (int k = 0; k < 4; k++) {
            struct { uint64_t flag, dst, max_ticks; uint32_t want, max_iter; } pc { a, a + 256, uint64_t(lim * 1e6 / per), uint32_t(k + 1), 2000000 }; p[64] = 0; p[1] = 100 + k;
            cb.begin(vk::CommandBufferBeginInfo()); cb.bindPipeline(vk::PipelineBindPoint::eCompute, pipe); cb.pushConstants(pl, vk::ShaderStageFlagBits::eCompute, 0, 32, &pc); cb.dispatch(1, 1, 1);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead); cb.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, mb, {}, {}); cb.end();
            auto f = d.createFence({}); auto t0 = clk::now(); Q.submit(vk::SubmitInfo({}, {}, cb), f); double tw = 0;
            if (k < 3) { std::this_thread::sleep_for(std::chrono::milliseconds(3)); p[1] = 200 + k; _mm_sfence(); p[0] = k + 1; _mm_sfence(); tw = us(t0); }
            double seen = 0; while (d.getFenceStatus(f) != vk::Result::eSuccess) { if (!seen && p[64] != 0) seen = us(t0); if (us(t0) > 3e6) { printf("  no end after 3 s\n"); return 1; } }
            printf("  %s: %s, %u loops, waited %.0f us, data %u, result visible %.0f us and fence %.0f us after the write\n", k < 3 ? "flag " : "never", p[64] == 1 ? "seen" : "time limit", p[65], p[66] * per / 1e3, p[67], (seen ? seen : us(t0)) - tw, us(t0) - tw); d.destroyFence(f);
        }
    }
}
