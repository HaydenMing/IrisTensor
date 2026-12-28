"""Record a fixed training step once and advance data/AdamW time on GPU.

This module is private to train_vulkan, under its exclusive context lock.
A capture sees the same allocation lifetimes and barriers as an ordinary
step. The recorded descriptors pin all referenced storage until close.
"""
from collections import Counter
from contextlib import ExitStack

from ._runtime import Buffer, batch, context
from ._vk_plan import seed

_DYNAMIC = frozenset(('vkt_embed','vkt_loss','vkt_index','vkn_adamw','vkn_adamw4'))


class StepGraph:
    def __init__(self):
        self.ctx = context()
        self.resources = ExitStack()
        self.segments = []
        self.submissions = []
        self.counts, self.variants = Counter(), Counter()
        self.pinned = []
        self.next_step = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.resources.close()
        finally:
            for block in self.pinned:
                self.ctx.release(block)
            self.pinned.clear()
            self.submissions.clear()

    def capture_step(self, model):
        c,ctx = model.c,self.ctx
        if ctx.depth or ctx.pending or ctx.capture is not None or self.segments or model.step_number:
            raise RuntimeError('Graph recording requires a freshly reset decoder')
        if ctx.bindings < 5:
            raise RuntimeError('Replay needs five compute SSBOs')
        self.clock = Buffer((2,))
        seed(self.clock,0,1,0,0,0.)
        self.steps = c.steps
        self.model = model
        ctx.capture = self
        try:
            with batch():
                ctx.run('vk_progress',(self.clock,),(c.batch_size*(c.seq_len+1),0,0,0,0,0.),(1,1,1))
                self.loss = model.train_step(0)
            # Only recorded -- no parameter update was submitted yet.
            model.step_number = 0
            used = {b for chunk in self.segments for _,blocks,_,_,_ in chunk
                    for b in blocks if b is not None}
            # Parameters, moments, output and clock are live. Remove transient
            # allocations from the normal recycler while the graph is usable.
            self.pinned = [b for b in ctx.free if b in used]
            ctx.free[:] = [b for b in ctx.free if b not in used]
            ctx.cache_bytes -= sum(b.cost for b in self.pinned)
            if not used.issubset(ctx.blocks):
                raise RuntimeError('Recorded storage was lost')
        finally:
            ctx.capture = None
        self._build()

    def record(self,entries):
        segment = []
        for name,pipe,buffers,push,grid,probe in entries:
            if probe:
                raise RuntimeError('Tuning during graph capture')
            blocks = tuple(None if b is None else b.block for b in buffers)
            if name in _DYNAMIC:
                pipe = self.ctx.pipeline(name+'_replay')
                blocks = blocks+(None,)*(4-len(blocks))+(self.clock.block,)
            if name=='mm' or name.startswith('mm_'):
                self.counts['mm'] += 1
                self.variants[name] += 1
            else:
                self.counts[name] += 1
            segment.append((pipe,blocks,push,grid,name))
        self.segments.append(segment)

    def _build(self):
        ctx = self.ctx
        v,d = ctx.v,ctx.dev
        if self.counts['vk_progress']!=1 or any(self.counts[k]!=1 for k in
                                                ('vkt_embed','vkt_index','vkt_loss')):
            raise RuntimeError('Invalid dynamic operations in the captured step')
        total = sum(map(len,self.segments))
        size = v.VkDescriptorPoolSize(type=v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      descriptorCount=ctx.bindings*total)
        descriptors = v.vkCreateDescriptorPool(d,v.VkDescriptorPoolCreateInfo(
            maxSets=total,pPoolSizes=[size]),None)
        self.resources.callback(v.vkDestroyDescriptorPool,d,descriptors,None)
        sets = v.vkAllocateDescriptorSets(d,v.VkDescriptorSetAllocateInfo(
            descriptorPool=descriptors,pSetLayouts=[ctx.dsl]*total))
        pool = v.vkCreateCommandPool(d,v.VkCommandPoolCreateInfo(
            queueFamilyIndex=ctx.family,flags=0),None)
        self.resources.callback(v.vkDestroyCommandPool,d,pool,None)
        cmds = v.vkAllocateCommandBuffers(d,v.VkCommandBufferAllocateInfo(
            commandPool=pool,level=v.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=len(self.segments)))
        # Retain the CFFI owners for the full replay lifetime.
        self.cmds,self.sets = cmds,sets
        bp = v.VK_PIPELINE_BIND_POINT_COMPUTE
        comp = v.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        slot = 0
        for j,segment in enumerate(self.segments):
            cmd = cmds[j]
            v.vkBeginCommandBuffer(cmd,v.VkCommandBufferBeginInfo(flags=0))
            prev = None
            updates = set()
            for i,(pipe,blocks,push,grid,name) in enumerate(segment):
                ds = sets[slot]
                ctx.write_blocks(ds,blocks)
                slot += 1
                if pipe != prev:
                    v.vkCmdBindPipeline(cmd,bp,pipe)
                    prev = pipe
                v.vkCmdBindDescriptorSets(cmd,bp,ctx.layout,0,1,[ds],0,None)
                v.vkCmdPushConstants(cmd,ctx.layout,v.VK_SHADER_STAGE_COMPUTE_BIT,
                                     0,len(push),v.ffi.from_buffer(push))
                v.vkCmdDispatch(cmd,*grid)
                # Only coalesce barriers across independent AdamW calls.
                # The first four buffers are private, the clock is read-only.
                if name in ('vkn_adamw','vkn_adamw4'):
                    if not updates.isdisjoint(blocks[:4]):
                        raise RuntimeError('Aliased optimizer buffers in replay')
                    updates.update(blocks[:4])
                    if i+1<len(segment) and segment[i+1][-1] in ('vkn_adamw','vkn_adamw4'):
                        continue
                    updates.clear()
                final = j+1==len(self.segments) and i+1==len(segment)
                barrier = ctx.host_barrier if final else ctx.memory_barrier
                dst = comp | v.VK_PIPELINE_STAGE_HOST_BIT if final else comp
                v.vkCmdPipelineBarrier(cmd,comp,dst,0,1,[barrier],0,None,0,None)
            v.vkEndCommandBuffer(cmd)
        # Retain modest submission sizes for Windows desktop responsiveness.
        for j in range(0,len(self.segments),4):
            group = [cmds[i] for i in range(j,min(j+4,len(self.segments)))]
            self.submissions.append(v.VkSubmitInfo(pCommandBuffers=group))

    def run(self,index):
        if not self.submissions or index != self.next_step or index>=self.steps:
            raise RuntimeError('Unexpected batch index during replay')
        ctx = self.ctx
        for submit in self.submissions:
            ctx.submit_and_wait(submit)
        ctx.counts.update(self.counts)
        ctx.variants.update(self.variants)
        self.next_step += 1
        self.model.step_number = self.next_step
        return self.loss
