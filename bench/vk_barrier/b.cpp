// What does a barrier between two GPU steps cost? GPU time of a chain of equal dispatches with and without the barrier of ggml_vk_sync_buffers.
// build: glslc -O --target-env=vulkan1.2 bench/vk_barrier/b.comp -o bench/raw/b.spv && g++ -O2 bench/vk_barrier/b.cpp -o bench/raw/vk_barrier -lvulkan
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>
int main() {
    vk::ApplicationInfo ai("b", 1, "", 1, VK_API_VERSION_1_2); auto inst = vk::createInstance({ {}, &ai }); vk::PhysicalDevice pd;
    for (auto d : inst.enumeratePhysicalDevices()) if (d.getProperties().vendorID == 0x1002) pd = d;
    if (!pd) return 1;
    uint32_t q = 0; auto qf = pd.getQueueFamilyProperties(); for (uint32_t i = 0; i < qf.size(); i++) if ((qf[i].queueFlags & vk::QueueFlagBits::eCompute) && !(qf[i].queueFlags & vk::QueueFlagBits::eGraphics)) q = i;
    printf("%s, queue family %u with %u queues\n", pd.getProperties().deviceName.data(), q, qf[q].queueCount); float pr = 1; vk::DeviceQueueCreateInfo qi({}, q, 1, &pr);
    vk::PhysicalDeviceVulkan12Features f12; f12.bufferDeviceAddress = true; vk::PhysicalDeviceFeatures f; f.shaderInt64 = true; vk::DeviceCreateInfo di({}, qi, {}, {}, &f); di.pNext = &f12; auto d = pd.createDevice(di); auto Q = d.getQueue(q, 0);
    std::ifstream in("bench/raw/b.spv", std::ios::binary); std::vector<char> s((std::istreambuf_iterator<char>(in)), {}); auto sm = d.createShaderModule({ {}, s.size(), (const uint32_t *) s.data() });
    vk::PushConstantRange r(vk::ShaderStageFlagBits::eCompute, 0, 16); auto pl = d.createPipelineLayout({ {}, {}, r }); auto pipe = d.createComputePipeline({}, { {}, { {}, vk::ShaderStageFlagBits::eCompute, sm, "main" }, pl }).value;
    auto b = d.createBuffer({ {}, 64u << 20, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress }); auto mr = d.getBufferMemoryRequirements(b); auto mp = pd.getMemoryProperties(); uint32_t t = 0;
    while (!((mr.memoryTypeBits >> t) & 1) || !(mp.memoryTypes[t].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) t++;
    vk::MemoryAllocateFlagsInfo mf(vk::MemoryAllocateFlagBits::eDeviceAddress); vk::MemoryAllocateInfo mi(mr.size, t); mi.pNext = &mf; auto m = d.allocateMemory(mi); d.bindBufferMemory(b, m, 0); uint64_t a = d.getBufferAddress({ b });
    auto cp = d.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, q }); auto cb = d.allocateCommandBuffers({ cp, vk::CommandBufferLevel::ePrimary, 1 })[0]; auto qp = d.createQueryPool({ {}, vk::QueryType::eTimestamp, 2 }); double per = pd.getProperties().limits.timestampPeriod / 1e3;
    const int N = 1000;
    auto run = [&](uint32_t groups, uint32_t loops, bool barrier) {
        std::vector<double> v;
        for (int k = 0; k < 15; k++) {
            cb.begin(vk::CommandBufferBeginInfo()); cb.resetQueryPool(qp, 0, 2); cb.bindPipeline(vk::PipelineBindPoint::eCompute, pipe); cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, qp, 0);
            for (int i = 0; i < N; i++) {
                struct { uint64_t a; uint32_t l; } pc { a + uint64_t(i % 16) * (4u << 20), loops }; cb.pushConstants(pl, vk::ShaderStageFlagBits::eCompute, 0, 12, &pc); cb.dispatch(groups, 1, 1);
                auto ac = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite; auto st = vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer;
                if (barrier || i % 16 == 15) cb.pipelineBarrier(st, st, {}, vk::MemoryBarrier(ac, ac), {}, {});
            }
            cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, qp, 1); cb.end(); auto fe = d.createFence({}); Q.submit(vk::SubmitInfo({}, {}, cb), fe); (void) d.waitForFences(fe, true, 5000000000ull); d.destroyFence(fe);
            uint64_t ts[2]; (void) d.getQueryPoolResults(qp, 0, 2, sizeof ts, ts, 8, vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait); if (k > 4) v.push_back((ts[1] - ts[0]) * per / N);
        }
        std::sort(v.begin(), v.end()); return v[v.size() / 2];
    };
    printf("%8s %6s | %14s %18s %12s\n", "groups", "loops", "with barrier", "1 barrier per 16", "difference");
    for (auto [g, l] : std::vector<std::pair<uint32_t, uint32_t>> { { 1, 1 }, { 16, 1 }, { 64, 1 }, { 224, 1 }, { 1024, 1 }, { 1024, 200 }, { 4096, 200 } }) { double x = run(g, l, true), y = run(g, l, false); printf("%8u %6u | %11.2f us %15.2f us %9.2f us\n", g, l, x, y, x - y); }
}
