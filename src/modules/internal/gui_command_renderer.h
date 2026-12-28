// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef VISIONG_MODULES_INTERNAL_GUI_COMMAND_RENDERER_H
#define VISIONG_MODULES_INTERNAL_GUI_COMMAND_RENDERER_H

#include "modules/internal/gui_nuklear_config.h"

#include <cstdint>
#include <memory>
#include <vector>

class ImageBuffer;

namespace visiong::gui::render {

struct Damage { int x=0, y=0, w=0, h=0; };
// A retained packed plane, displayed by the normal command stream in z order.
struct Sprite {
    std::shared_ptr<void> lease;
    const uint8_t* data=nullptr;
    int pitch=0, channels=0, red=0;
    int sx=0, sy=0, sw=0, sh=0;
    Damage visible{};
};
Damage include_sprites(Damage dirty, const std::vector<Sprite>& images);
Damage changes(const nk_command_buffer&,const std::vector<uint8_t>& previous,int w,int h);
void init(nk_command_buffer& canvas, nk_buffer& storage);
void clear(nk_command_buffer& canvas);
void render_commands_to_image(const nk_command_buffer& canvas,
                              ImageBuffer& target,
                              const std::vector<uint8_t>& atlas_data,
                              int atlas_w,
                              int atlas_h, const Damage* dirty,
                              const std::vector<Sprite>& images);

}  // namespace visiong::gui::render

#endif  // VISIONG_MODULES_INTERNAL_GUI_COMMAND_RENDERER_H
