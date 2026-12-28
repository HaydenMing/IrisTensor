"""Batched Vulkan 1.0 compute runtime for one logical device per process.

Descriptor sets, a command buffer and pipelines are reused. All storage is
HOST_VISIBLE | HOST_COHERENT, targeting integrated GPUs with shared memory.
"""
from __future__ import annotations

import atexit
from collections import Counter
from contextlib import ExitStack, contextmanager
import math
import operator
import os
from pathlib import Path
import struct
import threading
import warnings


_v = None
_device = None
_lock = threading.RLock()
_PUSH = struct.Struct("<5If")
_MAX_CACHE_BYTES = 64 * 1024**2
_MAX_CACHE_COUNT = 96
_MAX_DISPATCH = 32
# Bound the work per submit even if an application opens a long batch.
_MAX_WORK = 24_000_000_000
_MAX_BINDING_BYTES = 256 * 1024**2
_TYPES = {0: "other", 1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}


class VulkanError(RuntimeError):
    """No compatible runtime, device or configuration."""


def _vk():
    global _v
    if _v is None:
        try:
            import vulkan as vk
        except (OSError, ImportError) as exc:
            raise VulkanError(
                "Cannot load Vulkan. Install the Intel graphics driver with "
                "Vulkan support and the Python package vulkan. On Windows, "
                "use 64-bit Python and check that vulkan-1.dll is available."
            ) from exc
        _v = vk
    return _v


def _instance():
    v = _vk()
    app = v.VkApplicationInfo(pApplicationName="IrisTensor", apiVersion=v.VK_API_VERSION_1_0)
    try:
        return v.vkCreateInstance(v.VkInstanceCreateInfo(pApplicationInfo=app), None)
    except Exception as e:
        raise VulkanError(
            f"Cannot initialize Vulkan ({type(e).__name__}). Check your graphics driver."
        ) from e


def _scan(instance):
    v = _vk()
    for index, dev in enumerate(v.vkEnumeratePhysicalDevices(instance)):
        p = v.vkGetPhysicalDeviceProperties(dev)
        queues = v.vkGetPhysicalDeviceQueueFamilyProperties(dev)
        family = next((i for i, q in enumerate(queues)
                       if q.queueCount and q.queueFlags & v.VK_QUEUE_COMPUTE_BIT), None)
        api = p.apiVersion
        info = {
            'index': index, 'name': p.deviceName, 'type': _TYPES.get(p.deviceType, 'other'),
            'vendor_id': int(p.vendorID), 'device_id': int(p.deviceID),
            'driver_version': int(p.driverVersion),
            'api_version': f"{(api >> 22) & 127}.{(api >> 12) & 1023}.{api & 4095}",
            'compute': family is not None,
            'max_buffer_bytes': int(p.limits.maxStorageBufferRange),
        }
        yield info, dev, family


def list_devices():
    """Enumerate Vulkan devices without selecting one or allocating storage."""
    with _lock:
        instance = _instance()
        try:
            return [info for info, _, _ in _scan(instance)]
        finally:
            _vk().vkDestroyInstance(instance, None)


def _pick(candidates, selector):
    if selector is None or selector.strip().lower() in ("", "intel"):
        for info, dev, family in candidates:
            if info["vendor_id"] == 0x8086 and info["type"] == "integrated" and family is not None:
                return info, dev, family
        names = ", ".join(d[0]["name"] for d in candidates) or "(none)"
        raise VulkanError(
            f"No compute-capable Intel integrated GPU was found. Detected: {names}. "
            "Check the Intel driver. No CPU fallback. To explicitly test "
            "another Vulkan device set IRISTENSOR_DEVICE to its index before launch."
        )
    try:
        index = int(selector)
    except (TypeError, ValueError) as e:
        raise VulkanError("IRISTENSOR_DEVICE must be 'intel' or a non-negative index.") from e
    for info, dev, family in candidates:
        if info["index"] == index and family is not None:
            if info["type"] == "cpu":
                warnings.warn("Explicitly using a CPU Vulkan driver, not a physical GPU.",
                              RuntimeWarning, stacklevel=3)
            return info, dev, family
    raise VulkanError(f"No Vulkan compute device at index {index}. Check list_devices().")


def context():
    global _device
    with _lock:
        if _device is None:
            _device = _Device()
            atexit.register(_device.close)
        if _device.pid != os.getpid():
            raise VulkanError("A Vulkan context cannot be shared after fork. Use spawn instead.")
        return _device


def device_info():
    """The selected device, including type, vendor ID and per-buffer limit."""
    return dict(context().info)


def device_name():
    return device_info()["name"]


def is_available():
    """Return whether the selected Vulkan device and compute pipeline can initialize."""
    try:
        context()
        return True
    except Exception:
        return False


def stats():
    """Return a snapshot of completed Vulkan dispatches and cached memory."""
    ctx = context()
    with ctx.lock:
        ctx.flush()
        return dict(dispatches=sum(ctx.counts.values()), kernels=dict(ctx.counts),
                    submits=ctx.submits, gemm_variants=dict(ctx.variants),
                    uploads=ctx.uploads, uploaded_bytes=ctx.uploaded_bytes,
                    downloads=ctx.downloads, downloaded_bytes=ctx.downloaded_bytes,
                    tuning_dispatches=ctx.probes, allocated_bytes=sum(b.cost for b in ctx.blocks),
                    live_buffers=len(ctx.blocks)-len(ctx.free), cached_bytes=ctx.cache_bytes)


@contextmanager
def batch():
    """Group dependent Vulkan kernels. A host read or exiting the outer scope waits for completion."""
    ctx = context()
    with ctx.lock:
        ctx.depth += 1
        try:
            yield
        finally:
            ctx.depth -= 1
            if not ctx.depth:
                ctx.flush()


def synchronize():
    context().flush()


def empty_cache():
    """Return cached (never live) buffers to Vulkan."""
    ctx = context()
    with ctx.lock:
        ctx.flush()
        while ctx.free:
            old = ctx.free.pop()
            ctx.blocks.remove(old)
            ctx.cache_bytes -= old.cost
            old.close(ctx)


class _Allocation:
    """A reusable bound storage buffer, persistently mapped while it is owned."""
    def __init__(self, ctx, nbytes):
        v, dev = ctx.v, ctx.dev
        self.size = nbytes
        ctx.serial += 1
        self.serial = ctx.serial
        self.handle = v.vkCreateBuffer(dev, v.VkBufferCreateInfo(
            size=nbytes, usage=v.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode=v.VK_SHARING_MODE_EXCLUSIVE), None)
        self.memory = self.mapping = None
        try:
            req = v.vkGetBufferMemoryRequirements(dev, self.handle)
            self.cost = int(req.size)
            mem = ctx.memory
            must = v.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | v.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            choices = []
            for i in range(mem.memoryTypeCount):
                flags = mem.memoryTypes[i].propertyFlags
                if req.memoryTypeBits & (1 << i) and (flags & must) == must:
                    rank = 2 * bool(flags & v.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                    rank += bool(flags & v.VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                    choices.append((rank, i))
            if not choices:
                raise VulkanError("This GPU has no host-visible coherent storage buffer memory.")
            self.memory = v.vkAllocateMemory(dev, v.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=max(choices)[1]), None)
            v.vkBindBufferMemory(dev, self.handle, self.memory, 0)
            self.mapping = v.vkMapMemory(dev, self.memory, 0, self.size, 0)
        except BaseException:
            self.close(ctx)
            raise

    def close(self, ctx):
        v, dev = ctx.v, ctx.dev
        if self.mapping is not None:
            self.mapping = None
            v.vkUnmapMemory(dev, self.memory)
        v.vkDestroyBuffer(dev, self.handle, None)
        if self.memory is not None:
            v.vkFreeMemory(dev, self.memory, None)


class Buffer:
    """Immutable logical tensor storage. Only the engine writes fresh outputs."""
    __slots__ = ("ctx", "shape", "size", "block")

    def __init__(self, shape):
        self.ctx = context()
        self.shape = tuple(operator.index(s) for s in shape)
        self.size = math.prod(self.shape)
        if any(s <= 0 for s in self.shape):
            raise ValueError("Empty tensors are not supported.")
        if self.size > 0x7fffffff or self.size*4 > self.ctx.info["max_buffer_bytes"]:
            raise ValueError(f"Buffer requires {self.size*4} bytes, device limit is "
                             f"{self.ctx.info['max_buffer_bytes']} bytes.")
        self.block = self.ctx.acquire(self.size * 4)

    def __del__(self):
        block = getattr(self, "block", None)
        if block is not None:
            self.ctx.release(block)


class _Device:
    def __init__(self):
        self.v = _vk()
        self.pid = os.getpid()
        self.lock = threading.RLock()
        self.counts, self.variants = Counter(), Counter()
        self.submits = self.probes = self.serial = 0
        self.depth = self.work = self.binding_bytes = 0
        self.pending = []
        self.capture = None
        self.native_plan = {}
        self.uploads = self.downloads = self.uploaded_bytes = self.downloaded_bytes = 0
        self.descriptor_keys = [None] * _MAX_DISPATCH
        self.free, self.blocks = [], set()
        self.cache_bytes = 0
        self.closed = False
        self.cleanup = ExitStack()
        try:
            self._build()
        except BaseException:
            self.cleanup.close()
            raise

    def _build(self):
        v = self.v
        inst = _instance()
        self.cleanup.callback(v.vkDestroyInstance, inst, None)
        self.info, physical, family = _pick(list(_scan(inst)), os.environ.get("IRISTENSOR_DEVICE"))
        intel = self.info["type"] == "integrated" and self.info["vendor_id"] == 0x8086
        self.cache_limit = 192 * 1024**2 if intel else _MAX_CACHE_BYTES
        self.cache_count_limit = _MAX_CACHE_COUNT
        props = v.vkGetPhysicalDeviceProperties(physical)
        lim = props.limits
        self.max_blocks = int(lim.maxMemoryAllocationCount)
        # A fifth SSBO is used by the optional native fixed graph only.
        self.bindings = min(5,int(lim.maxPerStageDescriptorStorageBuffers),
                            int(lim.maxDescriptorSetStorageBuffers),int(lim.maxPerStageResources))
        self.family = family
        self.memory = v.vkGetPhysicalDeviceMemoryProperties(physical)
        queues = v.VkDeviceQueueCreateInfo(queueFamilyIndex=family, pQueuePriorities=[1.0])
        self.dev = d = v.vkCreateDevice(physical,
            v.VkDeviceCreateInfo(pQueueCreateInfos=[queues]), None)
        self.cleanup.callback(v.vkDestroyDevice, d, None)
        self.queue = v.vkGetDeviceQueue(d, family, 0)
        stage = v.VK_SHADER_STAGE_COMPUTE_BIT
        storage = v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        bindings = [v.VkDescriptorSetLayoutBinding(binding=i, descriptorType=storage,
                    descriptorCount=1, stageFlags=stage) for i in range(self.bindings)]
        dsl = v.vkCreateDescriptorSetLayout(d, v.VkDescriptorSetLayoutCreateInfo(
            pBindings=bindings), None)
        self.cleanup.callback(v.vkDestroyDescriptorSetLayout, d, dsl, None)
        self.dsl = dsl
        push = v.VkPushConstantRange(stageFlags=stage, offset=0, size=_PUSH.size)
        self.layout = v.vkCreatePipelineLayout(d, v.VkPipelineLayoutCreateInfo(
            pSetLayouts=[dsl], pPushConstantRanges=[push]), None)
        self.cleanup.callback(v.vkDestroyPipelineLayout, d, self.layout, None)
        pool_size = v.VkDescriptorPoolSize(type=storage, descriptorCount=self.bindings * _MAX_DISPATCH)
        pool = v.vkCreateDescriptorPool(d, v.VkDescriptorPoolCreateInfo(
            maxSets=_MAX_DISPATCH, pPoolSizes=[pool_size]), None)
        self.cleanup.callback(v.vkDestroyDescriptorPool, d, pool, None)
        self.ds = v.vkAllocateDescriptorSets(d, v.VkDescriptorSetAllocateInfo(
            descriptorPool=pool, pSetLayouts=[dsl] * _MAX_DISPATCH))
        self.pipes = {name: self._pipeline(name)
                      for name in ('mm', 'unary', 'binary', 'sum', 'ce')}
        cp = v.vkCreateCommandPool(d, v.VkCommandPoolCreateInfo(queueFamilyIndex=family,
            flags=v.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT), None)
        self.cleanup.callback(v.vkDestroyCommandPool, d, cp, None)
        self.cmd = v.vkAllocateCommandBuffers(d, v.VkCommandBufferAllocateInfo(
            commandPool=cp, level=v.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        self.fence = v.vkCreateFence(d, v.VkFenceCreateInfo(), None)
        self.cleanup.callback(v.vkDestroyFence, d, self.fence, None)
        self.begin_info = v.VkCommandBufferBeginInfo(flags=v.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
        self.submit_info = v.VkSubmitInfo(pCommandBuffers=[self.cmd])
        self.memory_barrier = v.VkMemoryBarrier(srcAccessMask=v.VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask=v.VK_ACCESS_SHADER_READ_BIT | v.VK_ACCESS_SHADER_WRITE_BIT)
        self.host_barrier = v.VkMemoryBarrier(srcAccessMask=v.VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask=v.VK_ACCESS_HOST_READ_BIT | v.VK_ACCESS_SHADER_READ_BIT | v.VK_ACCESS_SHADER_WRITE_BIT)

    def pipeline(self, name):
        with self.lock:
            if name not in self.pipes:
                self.pipes[name] = self._pipeline(name)
            return self.pipes[name]

    def _pipeline(self, name):
        v, d = self.v, self.dev
        code = (Path(__file__).with_name("shaders") / (name + ".spv")).read_bytes()
        module = v.vkCreateShaderModule(d, v.VkShaderModuleCreateInfo(
            codeSize=len(code), pCode=code), None)
        try:
            stage = v.VkPipelineShaderStageCreateInfo(stage=v.VK_SHADER_STAGE_COMPUTE_BIT,
                                                       module=module, pName="main")
            info = v.VkComputePipelineCreateInfo(layout=self.layout, stage=stage)
            pipe = v.vkCreateComputePipelines(d, v.VK_NULL_HANDLE, 1, [info], None)[0]
            self.cleanup.callback(v.vkDestroyPipeline, d, pipe, None)
            return pipe
        finally:
            v.vkDestroyShaderModule(d, module, None)

    def acquire(self, nbytes):
        with self.lock:
            for i in range(len(self.free) - 1, -1, -1):
                b = self.free[i]
                if b.size == nbytes:
                    self.cache_bytes -= b.cost
                    return self.free.pop(i)
            if len(self.blocks) >= self.max_blocks:
                if not self.free or self.capture is not None:
                    raise MemoryError("Vulkan memory allocation count exhausted. Release unused tensors.")
                old = self.free.pop(0)
                self.cache_bytes -= old.cost
                self.blocks.remove(old)
                old.close(self)
            b = _Allocation(self, nbytes)
            self.blocks.add(b)
            return b

    def release(self, b):
        with self.lock:
            if self.closed or self.pid != os.getpid():
                return
            self.free.append(b)
            self.cache_bytes += b.cost
            if self.capture is not None:
                # A later dispatch may reuse the allocation, but no handles
                # mentioned by a recorded descriptor may be destroyed.
                return
            while len(self.free) > self.cache_count_limit or self.cache_bytes > self.cache_limit:
                old = self.free.pop(0)
                self.cache_bytes -= old.cost
                self.blocks.remove(old)
                old.close(self)

    def run(self, name, buffers, params, groups, *, probe=False):
        """Keep all bound buffers alive until a single fence covers the batch."""
        with self.lock:
            if self.closed or self.pid != os.getpid():
                raise VulkanError("Vulkan device is no longer available.")
            if any(b is not None and b.ctx is not self for b in buffers):
                raise VulkanError("Cannot mix devices.")
            if name == "mm" and len(buffers) == 3:
                buffers = (*buffers, buffers[0])
            mm = name == "mm" or name.startswith("mm_")
            work = 2 * params[0] * params[1] * params[2] if mm else 0
            nbytes = sum(b.block.size for b in buffers if b is not None)
            if self.pending and (self.work + work > _MAX_WORK or
                                 self.binding_bytes + nbytes > _MAX_BINDING_BYTES):
                self.flush()
            groups = tuple(min(65535, g) for g in groups)
            pipe = self.pipeline(name)
            self.pending.append((name, pipe, tuple(buffers), _PUSH.pack(*params), groups, probe))
            self.work += work
            self.binding_bytes += nbytes
            if not self.depth or len(self.pending) >= _MAX_DISPATCH:
                self.flush()

    def _write_set(self, slot, buffers):
        # Serial numbers are monotone; handles alone may be recycled by a driver.
        key = tuple(b.block.serial if b is not None else 0 for b in buffers)
        if self.descriptor_keys[slot] == key:
            return
        self.write_blocks(self.ds[slot], tuple(b.block if b is not None else None for b in buffers))
        self.descriptor_keys[slot] = key

    def write_blocks(self, ds, blocks):
        v = self.v
        writes = []
        for binding, buf in enumerate(blocks):
            if buf is None:
                continue
            info = v.VkDescriptorBufferInfo(buffer=buf.handle, offset=0,
                                            range=buf.size)
            writes.append(v.VkWriteDescriptorSet(dstSet=ds, dstBinding=binding,
                descriptorType=v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=[info]))
        v.vkUpdateDescriptorSets(self.dev, len(writes), writes, 0, None)

    def flush(self):
        with self.lock:
            if not self.pending:
                return
            entries, self.pending = self.pending, []
            self.work = self.binding_bytes = 0
            if self.capture is not None:
                self.capture.record(entries)
                return
            v, d, cmd = self.v, self.dev, self.cmd
            bp = v.VK_PIPELINE_BIND_POINT_COMPUTE
            comp = v.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            v.vkResetCommandBuffer(cmd, 0)
            for slot, (_, _, buffers, _, _, _) in enumerate(entries):
                self._write_set(slot, buffers)
            v.vkBeginCommandBuffer(cmd, self.begin_info)
            last = None
            for slot, (name, pipe, buffers, push, xyz, _) in enumerate(entries):
                if name != last:
                    v.vkCmdBindPipeline(cmd, bp, pipe)
                    last = name
                v.vkCmdBindDescriptorSets(cmd, bp, self.layout, 0, 1, [self.ds[slot]], 0, None)
                v.vkCmdPushConstants(cmd, self.layout, v.VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, len(push), v.ffi.from_buffer(push))
                v.vkCmdDispatch(cmd, *xyz)
                final = slot == len(entries)-1
                barrier = self.host_barrier if final else self.memory_barrier
                target = comp | v.VK_PIPELINE_STAGE_HOST_BIT if final else comp
                v.vkCmdPipelineBarrier(cmd, comp, target, 0, 1, [barrier], 0, None, 0, None)
            v.vkEndCommandBuffer(cmd)
            self.submit_and_wait(self.submit_info)
            for name, _, _, _, _, probe in entries:
                if probe:
                    self.probes += 1
                elif name == "mm" or name.startswith("mm_"):
                    self.counts["mm"] += 1
                    self.variants[name] += 1
                else:
                    self.counts[name] += 1

    def submit_and_wait(self, submit):
        v,d = self.v,self.dev
        v.vkResetFences(d,1,[self.fence])
        try:
            v.vkQueueSubmit(self.queue,1,[submit],self.fence)
            v.vkWaitForFences(d,1,[self.fence],v.VK_TRUE,0xffffffffffffffff)
        except BaseException:
            # An interrupt can arrive between the C calls. Never recycle
            # a buffer or destroy a recorded pool while work is outstanding.
            v.vkDeviceWaitIdle(d)
            raise
        self.submits += 1

    def close(self):
        if self.pid != os.getpid():
            return
        with self.lock:
            if self.closed:
                return
            self.flush()
            self.closed = True
            try:
                self.v.vkDeviceWaitIdle(self.dev)
            finally:
                for b in self.blocks:
                    b.close(self)
                self.blocks.clear()
                self.free.clear()
                self.cleanup.close()
