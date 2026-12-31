/* Keep a hung scanner out of all SANE backends, including their USB discovery. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <libusb-1.0/libusb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ssize_t libusb_get_device_list(libusb_context *ctx, libusb_device ***list)
{
    typeof(&libusb_get_device_list) get_list = dlsym(RTLD_NEXT, "libusb_get_device_list");
    ssize_t count = get_list(ctx, list);
    const char *skip = getenv("SCANNER_SKIP_USB");
    if (!skip || count <= 0)
        return count;

    ssize_t kept = 0;
    for (ssize_t i = 0; i < count; ++i) {
        libusb_device *device = (*list)[i];
        char address[8];
        snprintf(address, sizeof(address), "%03u:%03u",
                 libusb_get_bus_number(device), libusb_get_device_address(device));
        if (strstr(skip, address))
            libusb_unref_device(device);
        else
            (*list)[kept++] = device;
    }
    (*list)[kept] = NULL;
    return kept;
}
