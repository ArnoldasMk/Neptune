// Peak rate of one instruction type. build and run: bench/vk_peak/run.sh
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>
int main(int argc, char ** argv) {
    vk::ApplicationInfo ai("b", 1, "", 1, VK_API_VERSION_1_2); auto inst = vk::createInstance({ {}, &ai }); vk::PhysicalDevice pd;
    for (auto d : inst.enumeratePhysicalDevices()) if (d.getProperties().vendorID == 0x1002) pd = d;
    if (!pd) return 1;
    uint32_t q = 0; auto qf = pd.getQueueFamilyProperties(); for (uint32_t i = 0; i < qf.size(); i++) if ((qf[i].queueFlags & vk::QueueFlagBits::eCompute) && !(qf[i].queueFlags & vk::QueueFlagBits::eGraphics)) q = i;
     float pr = 1; vk::DeviceQueueCreateInfo qi({}, q, 1, &pr);
    vk::PhysicalDeviceVulkan12Features f12; f12.bufferDeviceAddress = true; vk::PhysicalDeviceFeatures f; f.shaderInt64 = true; vk::DeviceCreateInfo di({}, qi, {}, {}, &f); di.pNext = &f12; auto d = pd.createDevice(di); auto Q = d.getQueue(q, 0);
    std::ifstream in(argv[1], std::ios::binary); std::vector<char> s((std::istreambuf_iterator<char>(in)), {}); auto sm = d.createShaderModule({ {}, s.size(), (const uint32_t *) s.data() });
    vk::PushConstantRange r(vk::ShaderStageFlagBits::eCompute, 0, 16); auto pl = d.createPipelineLayout({ {}, {}, r }); auto pipe = d.createComputePipeline({}, { {}, { {}, vk::ShaderStageFlagBits::eCompute, sm, "main" }, pl }).value;
    auto b = d.createBuffer({ {}, 64u << 20, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress }); auto mr = d.getBufferMemoryRequirements(b); auto mp = pd.getMemoryProperties(); uint32_t t = 0;
    while (!((mr.memoryTypeBits >> t) & 1) || !(mp.memoryTypes[t].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) t++;
    vk::MemoryAllocateFlagsInfo mf(vk::MemoryAllocateFlagBits::eDeviceAddress); vk::MemoryAllocateInfo mi(mr.size, t); mi.pNext = &mf; auto m = d.allocateMemory(mi); d.bindBufferMemory(b, m, 0); uint64_t a = d.getBufferAddress({ b });
    auto cp = d.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, q }); auto cb = d.allocateCommandBuffers({ cp, vk::CommandBufferLevel::ePrimary, 1 })[0]; auto qp = d.createQueryPool({ {}, vk::QueryType::eTimestamp, 2 }); double per = pd.getProperties().limits.timestampPeriod / 1e3;
    const int N = 4;
    auto run = [&](uint32_t groups, uint32_t loops, bool barrier) {
        std::vector<double> v;
        for (int k = 0; k < 9; k++) {
            cb.begin(vk::CommandBufferBeginInfo()); cb.resetQueryPool(qp, 0, 2); cb.bindPipeline(vk::PipelineBindPoint::eCompute, pipe); cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, qp, 0);
            for (int i = 0; i < N; i++) {
                struct { uint64_t a; uint32_t l; } pc { a + (argc > 4 ? 0 : uint64_t(i % 16) * (4u << 20)), loops }; cb.pushConstants(pl, vk::ShaderStageFlagBits::eCompute, 0, 12, &pc); cb.dispatch(groups, 1, 1);
                auto ac = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite; auto st = vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer;
                if (barrier || i % 16 == 15) cb.pipelineBarrier(st, st, {}, vk::MemoryBarrier(ac, ac), {}, {});
            }
            cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, qp, 1); cb.end(); auto fe = d.createFence({}); Q.submit(vk::SubmitInfo({}, {}, cb), fe); (void) d.waitForFences(fe, true, 5000000000ull); d.destroyFence(fe);
            uint64_t ts[2]; (void) d.getQueryPoolResults(qp, 0, 2, sizeof ts, ts, 8, vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait); if (k > 4) v.push_back((ts[1] - ts[0]) * per / N);
        }
        std::sort(v.begin(), v.end()); return v[v.size() / 2];
    };
    const uint32_t loops = atoi(argv[2]), ops = atoi(argv[3]); const double us = run(4096, loops, true); // 4096 x 64 lanes
    printf("%10.1f us  %6.2f T lane-instructions/s\n", us, 4096.0*64*loops*ops/us/1e6);
}
