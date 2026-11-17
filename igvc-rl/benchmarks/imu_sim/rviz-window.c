#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdint.h>

static Display *display;
static XImage *captures[2];

int move_window(unsigned long window, int x, int y, int width, int height) {
    if (!display) display = XOpenDisplay(NULL);
    if (!display) return 0;
    XMoveResizeWindow(display, window, x, y, width, height);
    XFlush(display);
    return 1;
}

const uint8_t *capture_window(unsigned long window, int slot, int *width, int *height, int *stride) {
    if (!display) display = XOpenDisplay(NULL);
    if (!display || slot < 0 || slot > 1) return NULL;
    XWindowAttributes a;
    if (!XGetWindowAttributes(display, window, &a) || a.map_state != IsViewable) return NULL;
    if (captures[slot]) XDestroyImage(captures[slot]);
    XImage *img = XGetImage(display, window, 0, 0, a.width, a.height, AllPlanes, ZPixmap);
    captures[slot] = img;
    if (!img || img->bits_per_pixel != 32) return NULL;
    *width = img->width;
    *height = img->height;
    *stride = img->bytes_per_line;
    return (const uint8_t *)img->data;
}
