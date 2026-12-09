#include "taichi/ui/gui/gui.h"

// Window functions for a Linux build without X11 (TI_WITH_X11=OFF). A GUI
// created with show_gui=false never calls them, so drawing to the canvas and
// saving images keep working; asking for a window raises an error.
#if defined(TI_GUI_HEADLESS)

namespace taichi {

namespace {
[[noreturn]] void no_window() {
  TI_ERROR(
      "This build of NW Engine has no window support (built with "
      "TI_WITH_X11=OFF). Use ti.GUI(show_gui=False) to draw to images, or a "
      "build with TI_WITH_X11=ON to open a window.");
}
}  // namespace

void GUI::process_event() {
  no_window();
}

void GUI::create_window() {
  no_window();
}

void GUI::redraw() {
  no_window();
}

void GUI::set_title(std::string title) {
  no_window();
}

GUI::~GUI() {
}

}  // namespace taichi

#endif
