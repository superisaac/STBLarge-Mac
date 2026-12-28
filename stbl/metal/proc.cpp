// The files of Linux's /proc that the engine reads its memory counters from, written from macOS's own (docs/metal.md, section 5.4).
// darwin_compat.h turns the engine's fopen into stbl_fopen: /proc/meminfo, /proc/vmstat and /proc/self/stat are the texts below, and
// every other path goes to fopen (there is no /proc on macOS, so a reader of another file of it finds none, as it is written to).
// Also what Linux says of a drive in /proc/diskstats and /sys, for core/calib.cu.
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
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

// The drive under a file's volume (dev: st_dev), and the bytes that it has read and written since the Mac started. In the I/O Registry the
// volume's media are below the drive's driver, which counts, and the driver is below the device, which has the name.
bool mtl_drive(dev_t dev, std::string &name, uint64_t &read, uint64_t &written) {
    const char *disk = devname(dev, S_IFBLK);
    io_registry_entry_t at = disk ? IOServiceGetMatchingService(kIOMainPortDefault, IOBSDNameMatching(kIOMainPortDefault, 0, disk)) : 0;
    bool counted = false;
    while (at) {
        const bool driver = IOObjectConformsTo(at, "IOBlockStorageDriver");
        const auto d = (CFDictionaryRef)IORegistryEntryCreateCFProperty(at, driver ? CFSTR("Statistics") : CFSTR("Device Characteristics"), nullptr, 0);
        if (d && driver) {
            const auto count = [&](CFStringRef k, uint64_t &v) {
                const auto n = (CFNumberRef)CFDictionaryGetValue(d, k);
                return n && CFNumberGetValue(n, kCFNumberSInt64Type, &v);
            };
            counted = count(CFSTR("Bytes (Read)"), read) && count(CFSTR("Bytes (Write)"), written);
        } else if (d) {
            char s[128] = "";
            if (const auto n = (CFStringRef)CFDictionaryGetValue(d, CFSTR("Product Name"))) CFStringGetCString(n, s, sizeof s, kCFStringEncodingUTF8);
            name = s;
        }
        if (d) CFRelease(d);
        io_registry_entry_t up = 0;
        IORegistryEntryGetParentEntry(at, kIOServicePlane, &up);
        IOObjectRelease(at);
        at = up;
    }
    return counted;
}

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
