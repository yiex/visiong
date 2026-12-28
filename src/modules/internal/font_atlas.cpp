// SPDX-License-Identifier: LGPL-3.0-or-later
// ImageBuffer also uses font baking in builds without the touch UI.
#define VISIONG_NUKLEAR_IMPLEMENTATION
#include "modules/internal/gui_nuklear_config.h"

#if VISIONG_WITH_GUI
#include "modules/internal/gui_font.h"
#include "modules/internal/gui_command_renderer.h"

#include <algorithm>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <unordered_map>
#include <cmath>

namespace visiong::gui {
// One read-only typeface mapping and one bounded mask cache for all three
// sizes. No extra font atlases or full-screen backing store per size.
struct UiFont::Impl {
    struct Face {
        Impl *owner = nullptr;
        nk_user_font handle{};
        float scale = 0;
        int baseline = 0;
        unsigned slot = 0;
        unsigned key(nk_rune cp) const { return (slot << 21) | (cp & 0x1fffffu); }
    } sizes[3];
    void* map = MAP_FAILED;
    size_t length = 0, mask_bytes = 0;
    nk_allocator allocator{};
    stbtt_fontinfo info{};
    std::unordered_map<unsigned,MaskGlyph> cache;
    static constexpr size_t limit = 128*1024;

    ~Impl() {
        if (map != MAP_FAILED) munmap(map,length);
    }
    int index(nk_rune cp) const {
        int i = stbtt_FindGlyphIndex(&info,cp);
        return i ? i : stbtt_FindGlyphIndex(&info,'?');
    }
    float advance(int i,const Face& face) const {
        int width = 0;
        stbtt_GetGlyphHMetrics(&info,i,&width,nullptr);
        return width*face.scale;
    }
    static float measure(nk_handle handle,float,const char* str,int n) {
        auto& face = *static_cast<Face*>(handle.ptr);
        auto& f = *face.owner;
        float result = 0;
        while (n > 0) {
            nk_rune cp = 0;
            const int used = nk_utf_decode(str,&cp,n);
            if (used <= 0) break;
            auto it = f.cache.find(face.key(cp));
            result += it == f.cache.end() ? f.advance(f.index(cp),face) : it->second.advance;
            n -= used;
            str += used;
        }
        return result;
    }
    const MaskGlyph* lookup(nk_rune cp, const Face& face) {
        unsigned key = face.key(cp);
        auto it = cache.find(key);
        if (it != cache.end()) return &it->second;
        const int i = index(cp);
        MaskGlyph glyph;
        int right = 0, bottom = 0;
        const auto scale = face.scale;
        stbtt_GetGlyphBitmapBox(&info,i,scale,scale,&glyph.x,&glyph.y,&right,&bottom);
        glyph.advance = advance(i,face);
        glyph.width = right-glyph.x;
        glyph.height = bottom-glyph.y;
        glyph.y += face.baseline;
        if (glyph.width > 0 && glyph.height > 0) {
            if (glyph.width > 256 || glyph.height > 256) return nullptr;
            glyph.mask.resize(glyph.width*glyph.height);
            stbtt_MakeGlyphBitmap(&info,glyph.mask.data(),glyph.width,glyph.height,
                                  glyph.width,scale,scale,i);
        }
        while (!cache.empty() && (cache.size() >= 512 || mask_bytes + glyph.mask.size() > limit)) {
            mask_bytes -= cache.begin()->second.mask.size();
            cache.erase(cache.begin());
        }
        mask_bytes += glyph.mask.size();
        return &cache.emplace(key,std::move(glyph)).first->second;
    }
};

UiFont::UiFont() = default;
UiFont::~UiFont() = default;
const nk_user_font* UiFont::load(float height,const char* path) {
    if (!path || !*path) {
        path = access("assets/font.ttf",R_OK)==0 ? "assets/font.ttf" : std::getenv("VISIONG_UI_FONT");
        if (!path) path = "/usr/share/visiong/visiong-ui.ttf";
    }
    if (!*path) return nullptr;
    auto f = std::make_unique<Impl>();
    const int fd = open(path,O_RDONLY|O_CLOEXEC);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=1024 && st.st_size<=16*1024*1024) {
        f->length = st.st_size;
        f->map = mmap(nullptr,f->length,PROT_READ,MAP_PRIVATE,fd,0);
    }
    close(fd);
    if (f->map==MAP_FAILED) return nullptr;
    const auto* bytes = static_cast<const unsigned char*>(f->map);
    if (std::memcmp(bytes,"\0\1\0\0",4) || !stbtt_InitFont(&f->info,bytes,0)) return nullptr;
    f->allocator.alloc = nk_malloc;
    f->allocator.free = nk_mfree;
    f->info.userdata = &f->allocator;
    const float h[] = {height,std::max(12.f,std::round(height*.83f)),std::round(height*1.55f)};
    for (unsigned i=0; i<3; ++i) {
        auto& face = f->sizes[i];
        face.owner = f.get();
        face.slot = i;
        face.scale = stbtt_ScaleForMappingEmToPixels(&f->info,std::round(h[i]*.86f));
        face.baseline = int(std::round(h[i]*.82f));
        face.handle.height = h[i];
        face.handle.width = Impl::measure;
        face.handle.userdata.ptr = &face;
    }
    state = std::move(f);
    return &state->sizes[0].handle;
}

const nk_user_font* UiFont::variant(const nk_user_font* font, unsigned size) {
    if (font->width != Impl::measure || size > 2) return font;
    return &static_cast<Impl::Face*>(font->userdata.ptr)->owner->sizes[size].handle;
}
const MaskGlyph* UiFont::glyph(const nk_user_font* font,nk_rune cp) {
    if (font->width != Impl::measure) return nullptr;
    auto face = static_cast<Impl::Face*>(font->userdata.ptr);
    return face->owner->lookup(cp,*face);
}
size_t UiFont::bytes() const { return state ? state->mask_bytes : 0; }
size_t UiFont::count() const { return state ? state->cache.size() : 0; }

void render::init(nk_command_buffer& canvas, nk_buffer& storage) {
    nk_buffer_init_default(&storage);
    nk_command_buffer_init(&canvas,&storage,NK_CLIPPING_ON);
}
void render::clear(nk_command_buffer& canvas) {
    nk_buffer_clear(canvas.base);
    nk_command_buffer_reset(&canvas);
}
} // namespace visiong::gui
#endif
