import struct
import sys
import threading

import pytest

from arty_engine import processor
from arty_engine.processor import (LINUX, MAC, UNREADABLE, WINDOWS, Core, Processor, choose_threads, library_in, linux_processor,
                                   mac_processor, read_processor, windows_processor)
from arty_engine.runtime import runs_a_pinned_release

RELEASE_FOLDER = "runtime-b12110-linux-x64"
FLAGS = "fpu sse4_2 avx avx2"
CORE_RELATION, CACHE_RELATION, PACKAGE_RELATION = 0, 2, 3
READ_TIMEOUT_SECONDS = 5


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def linux_machine(root, cores, flags=FLAGS, sysfs=True, slow="", cpu_max="", with_core_ids=True):
    blocks = []
    for number, (socket, cpus) in enumerate(cores):
        for cpu in cpus:
            core_id = f"\nphysical id\t: {socket}\ncore id\t\t: {number}" if with_core_ids else ""
            blocks.append((cpu, f"processor\t: {cpu}{core_id}\nflags\t\t: {flags}"))
            if sysfs:
                topology = root / f"sys/devices/system/cpu/cpu{cpu}/topology"
                write(topology / "thread_siblings_list", ",".join(str(sibling) for sibling in cpus))
                write(topology / "physical_package_id", str(socket))
    write(root / "proc/cpuinfo", "\n\n".join(block for _, block in sorted(blocks)) + "\n")
    if slow:
        write(root / "sys/devices/cpu_atom/cpus", slow)
        write(root / "sys/devices/cpu_core/cpus", "0-11")
    write(root / "self-cgroup", "0::/engine")
    write(root / "cgroup/cpu.stat", "usage_usec 0")
    if cpu_max:
        write(root / "cgroup/engine/cpu.max", cpu_max)
    return root


def read_linux(root, allowed):
    return linux_processor(root, allowed, cgroup=root / "cgroup", listing=root / "self-cgroup")


def paired(count, socket=0, start=0):
    return [(socket, (start + 2 * core, start + 2 * core + 1)) for core in range(count)]


def single(count, socket=0, start=0):
    return [(socket, (start + core,)) for core in range(count)]


def counted(found):
    return found.performance_cores, found.efficiency_cores, found.logical, found.sockets


def chosen(found):
    choice = choose_threads(found)
    return choice.threads, choice.prompt_threads


@pytest.mark.parametrize("cores, slow, counts, threads", [
    (single(4), "", (4, 0, 4, 1), (3, 4)),
    (paired(8), "", (8, 0, 16, 1), (7, 8)),
    (paired(6) + single(8, start=12), "12-19", (6, 8, 20, 1), (5, 14)),
    (paired(8) + paired(8, socket=1, start=16), "", (16, 0, 32, 2), (15, 16)),
    (single(1), "", (1, 0, 1, 1), (1, 1)),
    (single(3), "", (3, 0, 3, 1), (3, 3)),
], ids=["plain-4", "8-with-hyper-threads", "hybrid-6-and-8", "two-sockets", "one-core", "three-cores"])
def test_linux_machines(tmp_path, cores, slow, counts, threads):
    allowed = {cpu for _, cpus in cores for cpu in cpus}
    found = read_linux(linux_machine(tmp_path, cores, slow=slow), allowed)
    assert counted(found) == counts and chosen(found) == threads and found.cpu_limit is None


def test_without_the_topology_files_the_cores_come_from_cpuinfo(tmp_path):
    cores = paired(4) + paired(4, socket=1, start=8)
    found = read_linux(linux_machine(tmp_path, cores, sysfs=False), range(16))
    assert counted(found) == (8, 0, 16, 2)


@pytest.mark.parametrize("allowed, cpu_max, threads", [
    ({0, 1}, "", (1, 1)), ({0, 2}, "", (2, 2)), ({0, 2, 4, 6}, "", (3, 4)),
    (range(64), "200000 100000", (2, 2)), (range(64), "50000 100000", (1, 1)), (range(64), "400000 100000", (3, 4)),
    (range(64), "max 100000", (31, 32)),
], ids=["one-core-two-threads", "two-cpus", "four-of-32", "quota-2", "half-a-cpu", "quota-4", "no-quota"])
def test_a_container_gets_only_what_it_may_use(tmp_path, allowed, cpu_max, threads):
    assert chosen(read_linux(linux_machine(tmp_path, paired(32), cpu_max=cpu_max), allowed)) == threads


def test_an_older_cgroup_quota_and_one_above_the_engine_s_own_group_count(tmp_path):
    linux_machine(tmp_path, single(16))
    write(tmp_path / "self-cgroup", "5:memory:/other\n4:cpu,cpuacct:/box/engine")
    write(tmp_path / "cgroup/cpu/box/cpu.cfs_quota_us", "300000")
    write(tmp_path / "cgroup/cpu/box/cpu.cfs_period_us", "100000")
    write(tmp_path / "cgroup/cpu/box/engine/cpu.cfs_quota_us", "-1")
    write(tmp_path / "cgroup/cpu/box/engine/cpu.cfs_period_us", "100000")
    assert read_linux(tmp_path, range(16)).cpu_limit == 3


@pytest.mark.parametrize("flags, present", [
    ("avx2", {"avx2": True, "avx512": False, "amx": False}),
    ("avx2 avx512f", {"avx2": True, "avx512": True, "amx": False}),
    ("avx2 avx512f amx_bf16 amx_tile amx_int8", {"avx2": True, "avx512": True, "amx": True}),
])
def test_the_instruction_sets_come_from_the_flags(tmp_path, flags, present):
    assert read_linux(linux_machine(tmp_path, single(4), flags=flags), range(4)).describe()["instruction_sets"] == present


def test_an_unreadable_machine_is_unknown_and_changes_nothing(tmp_path):
    found = read_linux(tmp_path, range(8))
    assert found.cores == () and set(found.describe()["instruction_sets"].values()) == {None}
    assert found.describe()["cores"] is None
    choice = choose_threads(found)
    assert choice.settings == {} and choice.binding_arguments == [] and choice.why == UNREADABLE


def test_topology_without_core_ids_is_unknown_rather_than_guessed(tmp_path):
    assert read_linux(linux_machine(tmp_path, paired(4), sysfs=False, with_core_ids=False), range(8)).cores == ()


@pytest.mark.parametrize("error", [OSError("no"), ValueError("no"), AttributeError("no"), struct.error("no")])
def test_a_read_that_fails_is_unknown(error):
    def failing():
        raise error
    assert read_processor("linux", {LINUX: failing}) == Processor(LINUX)


def test_an_unlisted_system_is_unknown():
    assert read_processor("plan9") == Processor("")


def windows_record(relation, efficiency, masks):
    body = struct.pack("<BB20xH", 0, efficiency, len(masks))
    body += b"".join(struct.pack("<QH6x", mask, group) for group, mask in masks)
    return struct.pack("<II", relation, len(body) + 8) + body


def windows_bytes(cores, packages):
    records = [windows_record(PACKAGE_RELATION, 0, masks) for masks in packages]
    records.append(struct.pack("<II", CACHE_RELATION, 40) + b"\xff" * 32)
    return b"".join(records + [windows_record(CORE_RELATION, efficiency, masks) for efficiency, masks in cores])


HYBRID_WINDOWS = windows_bytes([(1, [(0, 0b11 << 2 * core)]) for core in range(6)]
                               + [(0, [(0, 1 << 12 + core)]) for core in range(8)], [[(0, 2 ** 20 - 1)]])


def test_a_hybrid_windows_machine_and_a_process_held_to_some_of_it():
    whole = windows_processor(HYBRID_WINDOWS, 2 ** 20 - 1, ())
    assert counted(whole) == (6, 8, 20, 1) and chosen(whole) == (5, 14)
    assert counted(windows_processor(HYBRID_WINDOWS, 0b1111 | 1 << 12, ())) == (2, 1, 5, 1)


def test_two_windows_sockets_in_two_processor_groups():
    cores = [(0, [(group, 0b11 << 2 * core)]) for group in (0, 1) for core in range(32)]
    found = windows_processor(windows_bytes(cores, [[(0, 2 ** 64 - 1)], [(1, 2 ** 64 - 1)]]), 0b11, ())
    assert counted(found) == (64, 0, 128, 2)


@pytest.mark.parametrize("broken", [HYBRID_WINDOWS[:-5], struct.pack("<II", 0, 0), b"\x00\x01"])
def test_a_damaged_windows_answer_is_unknown(broken):
    assert read_processor("win32", {WINDOWS: lambda: windows_processor(broken, 0, ())}) == Processor(WINDOWS)


def test_a_mac_with_two_kinds_of_cores_is_never_bound():
    numbers = {"hw.perflevel0.physicalcpu": 8, "hw.perflevel1.physicalcpu": 4, "hw.physicalcpu": 12, "hw.logicalcpu": 12,
               "hw.packages": 1}
    found = mac_processor(numbers.get)
    assert counted(found) == (8, 4, 12, 1) and chosen(found) == (7, 12) and not choose_threads(found).binds
    assert found.describe()["instruction_sets"] == {"avx2": False, "avx512": False, "amx": False}


def test_an_older_mac_and_an_unreadable_one():
    numbers = {"hw.physicalcpu": 4, "hw.logicalcpu": 8, "hw.packages": 1, "hw.optional.avx2_0": 1}
    found = mac_processor(numbers.get)
    assert counted(found) == (4, 0, 8, 1) and dict(found.instruction_sets)["avx2"] is True
    assert mac_processor({}.get) == Processor(MAC)


@pytest.mark.skipif(sys.platform not in processor.SYSTEMS, reason="this system has no reader")
def test_this_machine_can_be_read():
    found = read_processor()
    choice = choose_threads(found)
    assert 1 <= len(found.cores) <= found.logical and 1 <= choice.threads <= choice.prompt_threads <= len(found.cores)


def hybrid(system=LINUX):
    cores = tuple(Core((2 * core, 2 * core + 1)) for core in range(6)) + tuple(Core((12 + core,), fast=False) for core in range(8))
    return Processor(system, cores, 20, 1)


def test_binding_covers_the_performance_cores_and_prompts_keep_every_core():
    for system in (LINUX, WINDOWS):
        assert choose_threads(hybrid(system)).binding_arguments == ["-C", "fff", "-Cb", "fffff"]


def test_only_usable_cpus_are_ever_named_in_a_mask():
    held = windows_processor(HYBRID_WINDOWS, 0b0101 | 1 << 13, ())
    assert choose_threads(held).binding_arguments == ["-C", "5", "-Cb", "2005"]


def test_equal_cores_are_not_bound(tmp_path):
    assert choose_threads(read_linux(linux_machine(tmp_path, paired(8)), range(16))).binding_arguments == []


@pytest.mark.parametrize("text, name", [
    ("7f00-7f01 r-xp /srv/runtime/lib" + processor.CORE_WORD + "-cpu-zen4.so\n", "zen4"),
    (f"ntdll.dll\n{processor.CORE_WORD}-cpu-haswell.dll", "haswell"),
    (f"lib{processor.CORE_WORD}-base.so.0", ""),
])
def test_the_loaded_processor_library_is_named(text, name):
    assert library_in(text) == name


@pytest.mark.parametrize("folder, pinned", [
    (RELEASE_FOLDER, True), ("runtime-b12232-ptq-linux-cuda-12.8-x64", True), ("runtime-b1-linux-x64", False), ("build", False),
])
def test_only_releases_this_engine_pins_count_as_known(folder, pinned):
    assert runs_a_pinned_release(f"/srv/{folder}/arty-runtime-server") is pinned


def kinds_of_cores(root, **kinds):
    for kind, cpus in kinds.items():
        write(root / f"sys/devices/{kind}/cpus", cpus)
    return root


THREE_KINDS = paired(6) + single(8, start=12) + single(2, start=20)


@pytest.mark.parametrize("kinds, counts, threads, mask", [
    ({"cpu_core": "0-11", "cpu_atom": "12-19", "cpu_lowpower": "20-21"}, (6, 10, 22, 1), (5, 16), "fff"),
    ({"cpu_core": "0-11", "cpu_lowpower": "12-21"}, (6, 10, 22, 1), (5, 16), "fff"),
    ({"cpu_core": "0-11", "cpu_unheardof": "12-21"}, (6, 10, 22, 1), (5, 16), "fff"),
    ({"cpu_core": "0-11", "cpu_atom": "12-19"}, (6, 10, 22, 1), (5, 16), "fff"),
    ({}, (16, 0, 22, 1), (15, 16), ""),
], ids=["three-kinds", "no-atom-list", "a-kind-nobody-knows", "cores-in-no-list", "no-kinds"])
def test_only_the_performance_kind_counts_as_fast(tmp_path, kinds, counts, threads, mask):
    found = read_linux(kinds_of_cores(linux_machine(tmp_path, THREE_KINDS), **kinds), range(22))
    assert counted(found) == counts and chosen(found) == threads
    assert choose_threads(found).binding_arguments == (["-C", mask, "-Cb", "3fffff"] if mask else [])


def test_generation_on_one_thread_is_not_bound_because_the_runtime_would_not_apply_it():
    cores = (Core((0, 1)),) + tuple(Core((2 + core,), fast=False) for core in range(4))
    choice = choose_threads(Processor(LINUX, cores, 6, 1))
    assert (choice.threads, choice.prompt_threads, choice.binding_arguments) == (1, 5, [])


def test_an_affinity_on_efficiency_cores_only_uses_them_all_and_binds_nothing(tmp_path):
    found = read_linux(linux_machine(tmp_path, paired(6) + single(8, start=12), slow="12-19"), range(12, 20))
    assert counted(found) == (0, 8, 8, 1) and chosen(found) == (7, 8) and not choose_threads(found).binds


def test_one_cpu_without_a_sibling_list_leaves_cpuinfo_to_say_which_cpus_share_a_core(tmp_path):
    root = linux_machine(tmp_path, paired(4))
    (root / "sys/devices/system/cpu/cpu7/topology/thread_siblings_list").unlink()
    assert counted(read_linux(root, range(8))) == (4, 0, 8, 1)


def test_a_package_number_below_zero_counts_as_the_first_socket(tmp_path):
    root = linux_machine(tmp_path, single(4))
    for cpu in (0, 1):
        write(root / f"sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id", "-1")
    assert read_linux(root, range(4)).sockets == 1


def test_a_record_of_no_size_is_refused_rather_than_read_for_ever():
    refused = []

    def read():
        try:
            windows_processor(struct.pack("<II", CACHE_RELATION, 0), 0, ())
        except ValueError:
            refused.append(True)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(READ_TIMEOUT_SECONDS)
    assert refused == [True]


@pytest.mark.parametrize("system", [MAC, ""])
def test_a_system_that_cannot_bind_never_gets_a_mask(system):
    assert not choose_threads(hybrid(system)).binds


def test_a_hybrid_processor_with_no_cpu_numbers_is_not_bound():
    cores = (Core(), Core(), Core(fast=False))
    assert choose_threads(Processor(LINUX, cores, 3, 1)).binding_arguments == []


@pytest.mark.parametrize("last_cpu, bound", [(63, True), (64, False)])
def test_cpus_past_the_first_64_are_not_bound(last_cpu, bound):
    cores = (Core((0,)), Core((1,)), Core((last_cpu,), fast=False))
    assert choose_threads(Processor(LINUX, cores, 3, 1)).binds is bound


@pytest.mark.parametrize("cpu_max, limit", [("350000 100000", 3), ("199999 100000", 1), ("100000 0", None)])
def test_a_quota_is_cut_to_whole_cpus_and_a_period_of_zero_says_nothing(tmp_path, cpu_max, limit):
    assert read_linux(linux_machine(tmp_path, single(16), cpu_max=cpu_max), range(16)).cpu_limit == limit


def test_a_release_is_recognised_by_where_the_binary_really_is(tmp_path, monkeypatch):
    folder = tmp_path / RELEASE_FOLDER
    (folder / "sub").mkdir(parents=True)
    assert runs_a_pinned_release(str(folder / "sub" / ".." / "arty-runtime-server"))
    monkeypatch.chdir(folder)
    assert runs_a_pinned_release("arty-runtime-server")


def test_a_release_whose_number_only_starts_like_a_pinned_one_is_not_pinned():
    assert not runs_a_pinned_release("/srv/runtime-b121100-linux-x64/arty-runtime-server")


@pytest.mark.parametrize("performance_list", [None, ""], ids=["unreadable", "empty"])
def test_a_missing_performance_list_is_unknown_and_changes_no_thread_count(tmp_path, performance_list):
    root = linux_machine(tmp_path, paired(6) + single(8, start=12), slow="12-19")
    listed = root / "sys/devices/cpu_core/cpus"
    listed.unlink()
    if performance_list is not None:
        write(listed, performance_list)
    found = read_linux(root, range(20))
    shown = found.describe()
    assert (shown["cores"], shown["performance_cores"], shown["efficiency_cores"]) == (14, None, None)
    assert chosen(found) == (13, 14) and not choose_threads(found).binds
    assert "which are performance cores is unknown" in processor.summary(found)
    assert "0 performance" not in processor.summary(found)
    assert processor.without_cpu_numbers(found).describe()["performance_cores"] is None


def test_empty_files_for_every_processor_kind_say_nothing_about_the_cores(tmp_path):
    root = kinds_of_cores(linux_machine(tmp_path, paired(4)), cpu_core="", cpu_atom="")
    found = read_linux(root, range(8))
    assert counted(found) == (4, 0, 8, 1) and found.describe()["performance_cores"] == 4


def test_an_arm_processor_with_dot_product_is_noticed():
    assert processor.cpuinfo_instruction_sets([{"Features": "fp asimd asimddp"}]) == ((processor.DOTPROD, True),)
    assert processor.cpuinfo_instruction_sets([{"Features": "fp asimd"}]) == ()
    assert dict(processor.mac_processor({"hw.physicalcpu": 4, processor.MAC_DOTPROD: 1}.get).instruction_sets)[processor.DOTPROD]


@pytest.mark.parametrize("present, found", [({43}, True), (set(), False)])
def test_windows_notices_the_arm_dot_product_instructions(present, found):
    class Kernel:
        GetEnabledXStateFeatures = staticmethod(lambda: 0)
        IsProcessorFeaturePresent = staticmethod(lambda feature: feature in present)
    assert dict(processor.windows_instruction_sets(Kernel)).get(processor.DOTPROD, False) is found
