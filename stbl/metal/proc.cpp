// The files of Linux's /proc that the engine reads its memory counters from, written from macOS's own (docs/metal.md, section 5.4).
// darwin_compat.h turns the engine's fopen into stbl_fopen: /proc/meminfo, /proc/vmstat and /proc/self/stat are the texts below, and
// every other path goes to fopen (there is no /proc on macOS, so a reader of another file of it finds none, as it is written to).
#include <mach/mach.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include "mem_runtime.h"

#undef fopen

namespace {

bool counters(vm_statistics64_data_t *vm) {
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    return host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)vm, &n) == KERN_SUCCESS;
}

// MemAvailable: the pages that are free, purgeable, or a file's, as Linux's is. Measured on a 32 GiB Mac: an allocation past the free pages
// takes from the files' and from the other programs', which are compressed; nothing was swapped out up to 75% of this number, where the
// memory pressure went from normal to warning
unsigned long long available(const vm_statistics64_data_t &vm) {
    return ((unsigned long long)vm.free_count + vm.external_page_count + vm.purgeable_count) * getpagesize();
}

}  // namespace

int64_t mtl_available(void) {
    vm_statistics64_data_t vm = {};
    return counters(&vm) ? (int64_t)available(vm) : -1;
}

FILE *stbl_fopen(const char *path, const char *mode) {
    if (strncmp(path, "/proc/", 6)) return fopen(path, mode);
    vm_statistics64_data_t vm = {};
    if (!counters(&vm)) return fopen(path, mode);
    const unsigned long long page = (unsigned long long)getpagesize();
    char text[512] = "";
    if (!strcmp(path + 6, "meminfo")) {
        uint64_t total = 0;
        xsw_usage swap = {};
        size_t a = sizeof total, b = sizeof swap;
        sysctlbyname("hw.memsize", &total, &a, nullptr, 0);
        sysctlbyname("vm.swapusage", &swap, &b, nullptr, 0);
        snprintf(text, sizeof text, "MemTotal: %llu kB\nMemFree: %llu kB\nMemAvailable: %llu kB\nSwapTotal: %llu kB\nSwapFree: %llu kB\n",
                 (unsigned long long)total >> 10, vm.free_count * page >> 10, available(vm) >> 10, (unsigned long long)swap.xsu_total >> 10,
                 (unsigned long long)swap.xsu_avail >> 10);
    } else if (!strcmp(path + 6, "vmstat")) {  // in Linux's pages of 4 KiB
        snprintf(text, sizeof text, "pswpin %llu\npswpout %llu\n", vm.swapins * (page >> 12), vm.swapouts * (page >> 12));
    } else if (!strcmp(path + 6, "self/stat")) {  // field 12, the major faults; the fields before it are not the process's
        rusage ru = {};
        getrusage(RUSAGE_SELF, &ru);
        snprintf(text, sizeof text, "0 (stbl) R 0 0 0 0 0 0 0 0 %ld\n", ru.ru_majflt);
    } else {
        return fopen(path, mode);
    }
    FILE *f = fmemopen(nullptr, sizeof text, "w+");  // (a buffer of its own, freed by fclose)
    if (f) fputs(text, f), rewind(f);
    return f;
}
