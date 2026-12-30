// Neptune: how fast can a compute shader read the VRAM? build: g++ -O2 bench/vk_read_bw.cpp -lvulkan -o bench/raw/vk_read_bw ; run: vk_read_bw <spv> [MiB]
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
int main(int c, char ** v) {
    std::ifstream in(v[1], std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(in)), {}); const size_t size = (c > 2 ? atoi(v[2]) : 512) * 1048576ull;
    vk::ApplicationInfo ai("bw", 1, "", 1, VK_API_VERSION_1_2); auto inst = vk::createInstance({ {}, &ai }); auto pd = inst.enumeratePhysicalDevices()[0];
    printf("%s, %zu MiB\n", pd.getProperties().deviceName.data(), size >> 20); const double per = pd.getProperties().limits.timestampPeriod;
    auto qf = pd.getQueueFamilyProperties(); uint32_t q = 0; while (!(qf[q].queueFlags & vk::QueueFlagBits::eCompute) || (qf[q].queueFlags & vk::QueueFlagBits::eGraphics)) q++;
    float pr = 1; vk::DeviceQueueCreateInfo qi({}, q, 1, &pr); const char * ext[] = { "VK_KHR_8bit_storage" }; auto d = pd.createDevice(vk::DeviceCreateInfo({}, qi, {}, ext)); auto Q = d.getQueue(q, 0);
    auto mk = [&](size_t n) { auto b = d.createBuffer({ {}, n, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst }); auto r = d.getBufferMemoryRequirements(b); auto mp = pd.getMemoryProperties(); uint32_t t = 0;
        while (!((r.memoryTypeBits >> t) & 1) || !(mp.memoryTypes[t].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) t++; auto m = d.allocateMemory({ r.size, t }); d.bindBufferMemory(b, m, 0); return b; };
    auto A = mk(size), D = mk(4096); vk::DescriptorSetLayoutBinding bs[2] = { { 0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute }, { 1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute } };
    auto dl = d.createDescriptorSetLayout({ {}, bs }); vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, 8); auto pl = d.createPipelineLayout({ {}, dl, pcr });
    auto sm = d.createShaderModule({ {}, code.size(), (const uint32_t *) code.data() }); auto pipe = d.createComputePipeline({}, { {}, { {}, vk::ShaderStageFlagBits::eCompute, sm, "main" }, pl }).value;
    vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, 2); auto dp = d.createDescriptorPool({ {}, 1, ps }); auto ds = d.allocateDescriptorSets({ dp, dl })[0];
    vk::DescriptorBufferInfo ba(A, 0, VK_WHOLE_SIZE), bd(D, 0, VK_WHOLE_SIZE); d.updateDescriptorSets({ { ds, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &ba }, { ds, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bd } }, {});
    auto cp = d.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, q }); auto cb = d.allocateCommandBuffers({ cp, vk::CommandBufferLevel::ePrimary, 1 })[0]; auto qp = d.createQueryPool({ {}, vk::QueryType::eTimestamp, 2 });
    for (uint32_t fl : { 0u, 1u }) for (uint32_t kib : { 16u, 64u, 256u }) for (size_t part : { size, size_t(32) << 20, size_t(8) << 20 }) {
        std::vector<double> g; const uint32_t n = kib * 1024 / 16, wg = part / (kib * 1024), rep = std::max<size_t>(1, size / part);
        for (int r = 0; r < 12; r++) { cb.begin(vk::CommandBufferBeginInfo()); cb.resetQueryPool(qp, 0, 2); if (!r) cb.fillBuffer(A, 0, VK_WHOLE_SIZE, 0x3c3c3c3c);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eMemoryRead); auto bar = [&] { cb.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands, {}, mb, {}, {}); }; bar();
            cb.bindPipeline(vk::PipelineBindPoint::eCompute, pipe); cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pl, 0, ds, {}); uint32_t pc[2] = { n, fl }; cb.pushConstants(pl, vk::ShaderStageFlagBits::eCompute, 0, 8, pc);
            cb.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, qp, 0); for (uint32_t k = 0; k < rep; k++) { cb.dispatchBase(0, 0, 0, wg, 1, 1); bar(); } cb.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, qp, 1); cb.end();
            Q.submit(vk::SubmitInfo({}, {}, cb)); Q.waitIdle(); uint64_t t[2]; (void) d.getQueryPoolResults(qp, 0, 2, 16, t, 8, vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait); g.push_back(double(part) * rep / ((t[1] - t[0]) * per)); }
        std::sort(g.begin(), g.end()); printf("%s  %3u KiB per workgroup, %4zu MiB per dispatch: median %.0f max %.0f GB/s\n", fl ? "bytes to float" : "read only     ", kib, part >> 20, g[g.size() / 2], g.back()); }
}
