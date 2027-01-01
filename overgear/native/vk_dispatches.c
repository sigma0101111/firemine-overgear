// vk_dispatches.c: a library for LD_PRELOAD that writes one line on standard error for each compute dispatch that a program records with Vulkan:
//
//     [dispatch] <workgroups x> <workgroups y> <workgroups z>
//
// and passes the call on. The perf logger of llama.cpp's Vulkan backend times a node of the graph, so it does not see how many dispatches a node takes. The backend asks
// vkGetInstanceProcAddr, which it takes from the Vulkan loader's library, for every other function: that one call is the only one to stand in front of.
//
//     cc -O2 -shared -fPIC -o vk_dispatches.so vk_dispatches.c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// What vulkan.h calls PFN_vkVoidFunction, PFN_vkGetInstanceProcAddr and PFN_vkCmdDispatch: handles are pointers, and Linux has one calling convention.
typedef void (*any_function)(void);
typedef any_function (*get_function)(void * from, const char * name);
typedef void (*dispatch_function)(void * commands, uint32_t x, uint32_t y, uint32_t z);

static dispatch_function next_dispatch;
static get_function next_device_get;

static void logged_dispatch(void * commands, uint32_t x, uint32_t y, uint32_t z) {
    fprintf(stderr, "[dispatch] %u %u %u\n", x, y, z);
    next_dispatch(commands, x, y, z);
}

static any_function logged_device_get(void * device, const char * name);

static any_function in_front(const char * name, any_function found) {
    if (found && strcmp(name, "vkCmdDispatch") == 0) {
        next_dispatch = (dispatch_function) found;
        return (any_function) logged_dispatch;
    }
    if (found && strcmp(name, "vkGetDeviceProcAddr") == 0) {
        next_device_get = (get_function) found;
        return (any_function) logged_device_get;
    }
    return found;
}

static any_function logged_device_get(void * device, const char * name) {
    return in_front(name, next_device_get(device, name));
}

any_function vkGetInstanceProcAddr(void * instance, const char * name) {
    static get_function next;
    if (!next) {
        next = (get_function) dlsym(RTLD_NEXT, "vkGetInstanceProcAddr");
    }
    return next ? in_front(name, next(instance, name)) : NULL;
}
