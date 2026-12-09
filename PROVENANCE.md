# NW Engine source provenance

NW Engine maintains a fork of [Taichi](https://github.com/taichi-dev/taichi).
This source snapshot starts from upstream revision
`93c190f603b676ec1f8871e4f46cf5d5be89548e` and adds Linux ARM64 support for
native CUDA `sm_121` on NVIDIA GB10 with LLVM 22. The fork also incorporates
the changes in upstream Taichi v1.7.4
(`b4b956fdaa67fd3e198527fd607053ecb9bf4aa2`). Changes after those revisions
are by Shmuel Osovski.

The LLVM 22 adaptation draws on Hugh Perkins's
[Quadrants contribution](https://github.com/Genesis-Embodied-AI/quadrants/pull/394),
source revision `2486ff548b60ca21b48af1f15dfaec3f08665ffb`. The adapted code
is identified by this revision, not by a separate runtime dependency on
Quadrants.

The whole-kernel common subexpression elimination pass draws on
[Quadrants pull request 577](https://github.com/Genesis-Embodied-AI/quadrants/pull/577)
by Alexis DUBURCQ, source revision `d5ab903d461652e5ba573f35fdb08ed06e894c55`,
and on [Quadrants pull request 1013](https://github.com/Genesis-Embodied-AI/quadrants/pull/1013)
by Zhaofeng Luo and Hugh Perkins, source revision
`0fd0865b65faea626fd0c88cb8cb0535e2991261`.

Existing upstream copyright and license notices are retained in the
source. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the licensing
entry points, and [CITATION.cff](CITATION.cff) for the software and
upstream paper citations.
