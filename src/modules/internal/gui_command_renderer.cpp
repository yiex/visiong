// SPDX-License-Identifier: LGPL-3.0-or-later
#include "modules/internal/gui_command_renderer.h"
#include "modules/internal/gui_font.h"
#include "visiong/core/ImageBuffer.h"
#include "visiong/core/BufferStateMachine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace visiong::gui::render {
namespace {

struct Clip {
    int l, t, r, b;
    Clip intersect(int x, int y, int w, int h) const {
        return {std::max(l,x), std::max(t,y), std::min(r,x+w), std::min(b,y+h)};
    }
    bool empty() const { return l >= r || t >= b; }
};

int div255(int v) { return (v + 127) / 255; }
int mul(int a, int b) { return div255(a * b); }
int lerp(int a, int b, int t) { return div255(a * (255 - t) + b * t); }

// Integer coordinates identify pixels. Clips and spans use exclusive end points.
// All drawing, including text, goes through the same scissor.
class Surface {
    uint8_t* data;
    int channels, pitch, red, blue;
    Clip screen, clip;
    const uint8_t* atlas;
    int aw, ah;

    uint8_t* at(int x, int y) const {
        return data + static_cast<size_t>(y) * pitch + x * channels;
    }
    void blend(uint8_t* p, nk_color c, int a) const {
        if (!a) return;
        if (a == 255) {
            p[red] = c.r; p[1] = c.g; p[blue] = c.b;
            if (channels == 4) p[3] = 255;
            return;
        }
        // Straight alpha source-over. Keep chroma when drawing on transparent RGBA.
        if (channels == 4 && p[3] != 255) {
            const int sum = a * 255 + p[3] * (255 - a);
            p[3] = div255(sum);
            a = (a * 65025 + sum / 2) / sum;
        }
        p[red] = lerp(p[red], c.r, a);
        p[1] = lerp(p[1], c.g, a);
        p[blue] = lerp(p[blue], c.b, a);
    }

    void span(int y, int l, int r, nk_color c) const {
        l = std::max(l,clip.l);
        r = std::min(r,clip.r);
        if (r <= l || !c.a) return;
        uint8_t* p = at(l,y);
        int n = r - l;
        if (channels == 3) {
            const uint8_t a = red ? c.b : c.r, b = c.g, d = red ? c.r : c.b;
#if defined(__ARM_NEON)
            if (n >= 8) {
                const uint8x8x3_t fg = {{vdup_n_u8(a), vdup_n_u8(b), vdup_n_u8(d)}};
                if (c.a == 255) {
                    for (; n >= 8; n -= 8, p += 24) vst3_u8(p, fg);
                } else {
                    const auto alpha = vdup_n_u8(c.a), inv = vdup_n_u8(255 - c.a);
                    for (; n >= 8; n -= 8, p += 24) {
                        uint8x8x3_t dst = vld3_u8(p);
                        for (int k = 0; k < 3; ++k) {
                            auto v = vmlal_u8(vmull_u8(dst.val[k], inv), fg.val[k], alpha);
                            v = vaddq_u16(v, vdupq_n_u16(128));
                            dst.val[k] = vshrn_n_u16(vaddq_u16(v,vshrq_n_u16(v,8)),8);
                        }
                        vst3_u8(p,dst);
                    }
                }
            }
#endif
            if (c.a == 255) {
                for (; n; --n) { *p++ = a; *p++ = b; *p++ = d; }
                return;
            }
        }
        for (; n; --n, p += channels) blend(p,c,c.a);
    }

    void interval(int y, float l, float r, nk_color c) const {
        l = std::max(l, float(clip.l));
        r = std::min(r, float(clip.r));
        if (l >= r) return;
        int x = static_cast<int>(l);
        const int end = static_cast<int>(r);
        if (x == end) {
            blend(at(x,y), c, int(c.a * (r-l) + 0.5f));
            return;
        }
        if (l > x) {
            blend(at(x,y),c,int(c.a * (x+1-l) + 0.5f));
            ++x;
        }
        span(y,x,end,c);
        if (r > end) blend(at(end,y),c,int(c.a * (r-end) + 0.5f));
    }

    // One square-root per curved edge per scanline, no per-pixel distance field.
    void rect(int x, int y, int w, int h, float radius, int stroke, nk_color c,
              bool ellipse=false) const {
        const auto box = clip.intersect(x,y,w,h);
        if (box.empty() || !c.a) return;
        const float rx = ellipse ? w * .5f : std::min(radius, std::min(w,h) * .5f);
        const float ry = ellipse ? h * .5f : rx;
        for (int j = box.t; j < box.b; ++j) {
            float edge = std::min(j-y, y+h-j-1) + .5f;
            auto indent = [=](int inset) {
                if (edge >= ry || rx <= inset || ry <= inset) return float(inset);
                float f = (ry-edge) / (ry-inset);
                return rx - (rx-inset) * std::sqrt(std::max(0.f, 1.f-f*f));
            };
            float d = indent(0);
            if (!stroke || edge < stroke || 2*stroke >= w) {
                if (!d) span(j,x,x+w,c);
                else interval(j,x+d,x+w-d,c);
            } else {
                const float inner = indent(stroke);
                interval(j,x+d,x+inner,c);
                interval(j,x+w-inner,x+w-d,c);
            }
        }
    }

    void line(float ax, float ay, float bx, float by, int width, nk_color color) const {
        if (width < 1 || !color.a) return;
        float dx = bx - ax, dy = by - ay, r = .5f * width;
        const float inv = 1.f / std::max(1.e-6f, dx*dx + dy*dy);
        const float max2 = (r+.5f) * (r+.5f);
        int y0 = std::max(clip.t, int(std::floor(std::min(ay,by)-r)));
        int y1 = std::min(clip.b, int(std::ceil(std::max(ay,by)+r))+1);
        for (int y = y0; y < y1; ++y) {
            float left = std::min(ax,bx)-r, right = std::max(ax,bx)+r;
            if (std::abs(dy) > .01f) {
                float u = (y-ay)/dy, margin = (r+.5f)*(1.f+std::abs(dx/dy));
                left = std::max(left,ax+dx*u-margin);
                right = std::min(right,ax+dx*u+margin);
            }
            int begin = std::max(clip.l,int(std::floor(left)));
            int end = std::min(clip.r,int(std::ceil(right))+1);
            for (int x = begin; x < end; ++x) {
                const float t = std::clamp(((x-ax)*dx+(y-ay)*dy)*inv,0.f,1.f);
                float px = x-ax-t*dx, py = y-ay-t*dy, dist2 = px*px+py*py;
                if (dist2 >= max2) continue;
                float coverage = std::min(1.f, r+.5f-std::sqrt(dist2));
                blend(at(x,y),color,int(color.a * coverage + .5f));
            }
        }
    }

    // Scan only the annulus. The cross products select the angular window
    // without atan2 per pixel. A distance to the closer endpoint rounds
    // the two caps. A gauge uses two commands regardless of its value.
    void arc(const nk_command_arc& q) const {
        const float sweep=q.a[1]-q.a[0];
        if (!(sweep>0) || !q.r || !q.line_thickness || !q.color.a) return;
        const float half=.5f*q.line_thickness, outer=q.r+half+.5f;
        const float inner=std::max(0.f,q.r-half-.5f);
        const int bound=int(std::ceil(outer));
        const auto box=clip.intersect(q.cx-bound,q.cy-bound,bound*2+1,bound*2+1);
        if (box.empty()) return;
        const float x0=std::cos(q.a[0]), y0=std::sin(q.a[0]);
        const float x1=std::cos(q.a[1]), y1=std::sin(q.a[1]);
        const bool wide=sweep>3.14159265f;
        for (int y=box.t;y<box.b;++y) {
            const float dy=y-q.cy;
            const int out=int(std::sqrt(std::max(0.f,outer*outer-dy*dy)));
            const int in=int(std::sqrt(std::max(0.f,inner*inner-dy*dy)));
            const int end=std::min(q.cx+out+1,box.r);
            for (int x=std::max(q.cx-out,box.l);x<end;++x) {
                if (x>q.cx-in && x<q.cx+in) { x=q.cx+in-1; continue; }
                const float dx=x-q.cx;
                const bool a=x0*dy>=y0*dx, b=x1*dy<=y1*dx;
                float dist;
                if (wide ? (a || b) : (a && b)) {
                    dist=std::abs(std::sqrt(dx*dx+dy*dy)-q.r);
                } else {
                    float ax=dx-x0*q.r, ay=dy-y0*q.r, bx=dx-x1*q.r, by=dy-y1*q.r;
                    float d2=std::min(ax*ax+ay*ay,bx*bx+by*by);
                    if (d2>=(half+.5f)*(half+.5f)) continue;
                    dist=std::sqrt(d2);
                }
                float amount=std::clamp(half+.5f-dist,0.f,1.f);
                blend(at(x,y),q.color,int(q.color.a*amount+.5f));
            }
        }
    }

    void triangle(const nk_command_triangle_filled& q) const {
        const struct nk_vec2i points[] = {q.a,q.b,q.c};
        const int y0 = std::min({q.a.y,q.b.y,q.c.y}), y1 = std::max({q.a.y,q.b.y,q.c.y});
        for (int y = std::max(clip.t,y0); y < std::min(clip.b,y1); ++y) {
            float xs[2];
            int count = 0;
            for (int i = 0; i < 3; ++i) {
                const auto a = points[i], b = points[(i+1)%3];
                if ((a.y > y) != (b.y > y))
                    xs[count++] = a.x + (y+.5f-a.y)*(b.x-a.x)/(b.y-a.y);
            }
            if (count == 2) interval(y,std::min(xs[0],xs[1]),std::max(xs[0],xs[1]),q.color);
        }
    }

    void text(const nk_command_text& q) const {
        if (!q.font || !q.font->userdata.ptr || !q.foreground.a) return;
        const auto* font = static_cast<const nk_font*>(q.font->userdata.ptr);
        const auto bounds = clip.intersect(q.x-1,q.y-1,q.w+2,int(std::ceil(q.height))+3);
        if (bounds.empty()) return;
        float pen = q.x;
        for (int off = 0; off < q.length && pen < bounds.r;) {
            nk_rune ch = 0;
            const int bytes = nk_utf_decode(q.string+off,&ch,q.length-off);
            if (bytes <= 0) break;
            off += bytes;
            int x, y, w, h, stride;
            const uint8_t* source;
            if (const auto* g = UiFont::glyph(q.font,ch)) {
                x = int(std::floor(pen+.5f)) + g->x;
                y = q.y + g->y;
                w = stride = g->width;
                h = g->height;
                source = g->mask.data();
                pen += g->advance;
            } else {
                if (!atlas) continue;
                const auto* cached = nk_font_find_glyph(font,ch);
                if (!cached) cached = font->fallback;
                if (!cached) continue;
                x = int(std::floor(pen+cached->x0+.5f));
                y = int(std::floor(q.y+cached->y0+.5f));
                pen += cached->xadvance;
                const int u = std::clamp(int(cached->u0 * aw + .5f),0,aw);
                const int v = std::clamp(int(cached->v0 * ah + .5f),0,ah);
                w = std::min(aw,int(cached->u1 * aw + .5f)) - u;
                h = std::min(ah,int(cached->v1 * ah + .5f)) - v;
                if (w <= 0 || h <= 0) continue;
                stride = aw;
                source = atlas + v*aw+u;
            }
            const auto area = bounds.intersect(x,y,w,h);
            if (area.empty()) continue;
            for (int j = area.t; j < area.b; ++j) {
                const auto* mask = source + (j-y)*stride + (area.l-x);
                auto* dst = at(area.l,j);
                for (int i = area.l; i < area.r; ++i, ++mask, dst += channels) {
                    if (*mask) blend(dst,q.foreground,mul(*mask, q.foreground.a));
                }
            }
        }
    }

public:
    Surface(ImageBuffer& target, const uint8_t* glyphs, int w, int h,const Damage* dirty)
        : data(static_cast<uint8_t*>(target.get_data())),
          channels(target.format == RK_FMT_RGBA8888 ? 4 : 3), pitch(target.w_stride * channels),
          red(target.format == RK_FMT_BGR888 ? 2 : 0), blue(2-red),
          screen{0,0,target.width,target.height}, clip(screen), atlas(glyphs), aw(w), ah(h) {
        if (dirty) clip = screen = screen.intersect(dirty->x,dirty->y,dirty->w,dirty->h);
        if (!data || target.w_stride < target.width)
            throw std::runtime_error("[GUI] Invalid canvas buffer");
    }

    void image(const nk_command_image& q, const Sprite& src) {
        const auto box=clip.intersect(q.x,q.y,q.w,q.h);
        if (box.empty()) return;
        const bool direct=src.channels==3 && channels==3 && src.red==red;
        const int dx=box.l-q.x, start=(2*dx+1)*src.sw, denom=2*q.w;
        const int first=src.sx+start/denom, fraction=start%denom;
        const int inc=src.sw/q.w*src.channels, rem=(2*src.sw)%denom;
        for (int y=box.t; y<box.b; ++y) {
            const int sy=src.sy+(2*(y-q.y)+1)*src.sh/(2*q.h);
            const uint8_t* row=src.data+size_t(sy)*src.pitch;
            uint8_t* dst=at(box.l,y);
            if (direct && q.w==src.sw) {
                std::memcpy(dst,row+first*3,size_t(box.r-box.l)*3);
                continue;
            }
            if (direct && rem==0) {
                int x=box.l, offset=first*3;
#if defined(__ARM_NEON)
                if (inc==6) {
                    // Exact 2:1 downsampling takes the odd source pixel of
                    // each pair. Read 16 complete pixels, even on clipped rows.
                    for (;x+8<=box.r;x+=8,dst+=24,offset+=48) {
                        const auto pixels=vld3q_u8(row+offset-3);
                        uint8x8x3_t out;
                        for (int c=0;c<3;++c) {
                            const auto a=pixels.val[c];
                            out.val[c]=vuzp_u8(vget_low_u8(a),vget_high_u8(a)).val[1];
                        }
                        vst3_u8(dst,out);
                    }
                }
#endif
                for (;x<box.r;++x,offset+=inc,dst+=3) {
                    dst[0]=row[offset]; dst[1]=row[offset+1]; dst[2]=row[offset+2];
                }
                continue;
            }
            // Exact pixel-center sampling. Advance by integer quotient and
            // remainder to keep division out of the ARM inner loop.
            int frac=fraction, offset=first*src.channels;
            for (int x=box.l;x<box.r;++x,dst+=channels) {
                const uint8_t* p=row+offset;
                if (direct) {
                    dst[0]=p[0]; dst[1]=p[1]; dst[2]=p[2];
                } else if (src.channels==1) {
                    dst[0]=dst[1]=dst[2]=p[0];
                    if (channels==4) dst[3]=255;
                } else {
                    blend(dst,nk_rgb(p[src.red],p[1],p[2-src.red]),src.channels==4?p[3]:255);
                }
                offset+=inc;
                frac+=rem;
                if (frac>=denom) { frac-=denom; offset+=src.channels; }
            }
        }
    }
    void draw(const nk_command* cmd, const std::vector<Sprite>& sprites) {
        switch (cmd->type) {
            case NK_COMMAND_IMAGE: {
                const auto& q=*reinterpret_cast<const nk_command_image*>(cmd);
                if (size_t(q.img.handle.id)>=sprites.size())
                    throw std::runtime_error("[GUI] Invalid image command");
                image(q,sprites[q.img.handle.id]);
                break;
            }
            case NK_COMMAND_SCISSOR: {
                const auto& q = *reinterpret_cast<const nk_command_scissor*>(cmd);
                clip = screen.intersect(q.x,q.y,q.w,q.h);
                break;
            }
            case NK_COMMAND_RECT: {
                const auto& q = *reinterpret_cast<const nk_command_rect*>(cmd);
                rect(q.x,q.y,q.w,q.h,q.rounding,q.line_thickness,q.color);
                break;
            }
            case NK_COMMAND_RECT_FILLED: {
                const auto& q = *reinterpret_cast<const nk_command_rect_filled*>(cmd);
                rect(q.x,q.y,q.w,q.h,q.rounding,0,q.color);
                break;
            }
            case NK_COMMAND_CIRCLE: {
                const auto& q = *reinterpret_cast<const nk_command_circle*>(cmd);
                rect(q.x,q.y,q.w,q.h,0,q.line_thickness,q.color,true);
                break;
            }
            case NK_COMMAND_CIRCLE_FILLED: {
                const auto& q = *reinterpret_cast<const nk_command_circle_filled*>(cmd);
                rect(q.x,q.y,q.w,q.h,0,0,q.color,true);
                break;
            }
            case NK_COMMAND_LINE: {
                const auto& q = *reinterpret_cast<const nk_command_line*>(cmd);
                line(q.begin.x,q.begin.y,q.end.x,q.end.y,q.line_thickness,q.color);
                break;
            }
            case NK_COMMAND_ARC:
                arc(*reinterpret_cast<const nk_command_arc*>(cmd));
                break;
            case NK_COMMAND_POLYLINE: {
                const auto& q=*reinterpret_cast<const nk_command_polyline*>(cmd);
                for (int i=1; i<q.point_count; ++i) {
                    const auto a=q.points[i-1], b=q.points[i];
                    line(a.x,a.y,b.x,b.y,q.line_thickness,q.color);
                }
                break;
            }
            case NK_COMMAND_TRIANGLE_FILLED:
                triangle(*reinterpret_cast<const nk_command_triangle_filled*>(cmd));
                break;
            case NK_COMMAND_TEXT: {
                const auto& q = *reinterpret_cast<const nk_command_text*>(cmd);
                text(q);
                break;
            }
            default: break;
        }
    }
};

}  // namespace

// Command comparison needs no second framebuffer. It is used only when
// the GUI owns the canvas and starts by painting an opaque background.
Damage changes(const nk_command_buffer& canvas,const std::vector<uint8_t>& old,
               int width,int height) {
    const Damage full{0,0,width,height};
    if (canvas.begin || old.empty() || !canvas.end) return full;
    const auto* data = static_cast<const uint8_t*>(nk_buffer_memory_const(canvas.base));
    if (canvas.end == old.size() && !std::memcmp(data,old.data(),old.size())) return {};
    Clip b{width,height,0,0};
    auto mark = [&](int x,int y,int r,int d) {
        b.l = std::min(b.l,std::max(0,x-2));
        b.t = std::min(b.t,std::max(0,y-2));
        b.r = std::max(b.r,std::min(width,r+2));
        b.b = std::max(b.b,std::min(height,d+2));
    };
    auto include = [&](const nk_command *c) {
        switch(c->type) {
#define VG_MARK_BOX(KIND,Type) case KIND: { const auto *q = reinterpret_cast<const Type*>(c); \
                    mark(q->x,q->y,q->x+q->w,q->y+q->h); break; }
        VG_MARK_BOX(NK_COMMAND_IMAGE,nk_command_image)
        VG_MARK_BOX(NK_COMMAND_RECT,nk_command_rect)
        VG_MARK_BOX(NK_COMMAND_RECT_FILLED,nk_command_rect_filled)
        VG_MARK_BOX(NK_COMMAND_CIRCLE,nk_command_circle)
        VG_MARK_BOX(NK_COMMAND_CIRCLE_FILLED,nk_command_circle_filled)
#undef VG_MARK_BOX
        case NK_COMMAND_TEXT: {
            const auto *q = reinterpret_cast<const nk_command_text*>(c);
            mark(q->x-1,q->y-1,q->x+q->w+2,q->y+int(std::ceil(q->height))+3);
            break;
        }
        case NK_COMMAND_LINE: {
            const auto *q = reinterpret_cast<const nk_command_line*>(c);
            int r = q->line_thickness/2+1;
            mark(std::min(q->begin.x,q->end.x)-r,std::min(q->begin.y,q->end.y)-r,
                 std::max(q->begin.x,q->end.x)+r,std::max(q->begin.y,q->end.y)+r);
            break;
        }
        case NK_COMMAND_ARC: {
            const auto *q = reinterpret_cast<const nk_command_arc*>(c);
            int r=q->r + q->line_thickness/2 + 1;
            mark(q->cx-r,q->cy-r,q->cx+r+1,q->cy+r+1);
            break;
        }
        case NK_COMMAND_POLYLINE: {
            const auto *q = reinterpret_cast<const nk_command_polyline*>(c);
            int r=q->line_thickness/2+1;
            for (int i=0;i<q->point_count;++i) {
                const auto p=q->points[i];
                mark(p.x-r,p.y-r,p.x+r+1,p.y+r+1);
            }
            break;
        }
        default: return false; // scissor or topology change, play back everything
        }
        return true;
    };
    size_t pos=0, prev=0;
    while (pos<canvas.end && prev<old.size()) {
        const auto* a = reinterpret_cast<const nk_command*>(data+pos);
        const auto* z = reinterpret_cast<const nk_command*>(old.data()+prev);
        if (a->type != z->type || a->next<pos+sizeof(nk_command) || a->next>canvas.end ||
            z->next<prev+sizeof(nk_command) || z->next>old.size()) return full;
        const size_t n = a->next-pos;
        if (n!=z->next-prev ||
            std::memcmp(data+pos+sizeof(nk_command),old.data()+prev+sizeof(nk_command),
                        n-sizeof(nk_command))) {
            if (!include(a) || !include(z)) return full;
        }
        pos = a->next;
        prev = z->next;
    }
    if (pos!=canvas.end || prev!=old.size()) return full;
    return b.empty() ? Damage{} : Damage{b.l,b.t,b.r-b.l,b.b-b.t};
}

Damage include_sprites(Damage dirty,const std::vector<Sprite>& images) {
    for (const auto& s:images) {
        const auto& r=s.visible;
        if (!dirty.w || !dirty.h) { dirty=r;continue; }
        const int x=std::min(dirty.x,r.x), y=std::min(dirty.y,r.y);
        dirty={x,y,std::max(dirty.x+dirty.w,r.x+r.w)-x,std::max(dirty.y+dirty.h,r.y+r.h)-y};
    }
    return dirty;
}

void render_commands_to_image(const nk_command_buffer& canvas, ImageBuffer& target,
                              const std::vector<uint8_t>& atlas_data,
                              int atlas_w, int atlas_h, const Damage* dirty,
                              const std::vector<Sprite>& sprites) {
    if (!target.is_valid()) throw std::invalid_argument("[GUI] Invalid target image");
    // The camera queues a slot again only when its last lease expires.
    // The USB worker can retain that lease without a staging copy. Detach
    // shared images (including NumPy views) before changing any pixels.
    if (target.format != RK_FMT_BGR888 && target.format != RK_FMT_RGB888 &&
        target.format != RK_FMT_RGBA8888)
        target = target.to_format(RK_FMT_BGR888);
    else target.make_overlay_writable();

    for (const auto& s:sprites)
        if (s.data==target.get_data())
            throw std::invalid_argument("[GUI] Cannot draw an aliased image into itself");
    bufstate::prepare_cpu_write(target);
    Surface surface(target, atlas_data.data(), atlas_w, atlas_h, dirty);
    // The list owns the strings and may grow while laying out a page.
    // Resolve byte offsets only after the last primitive has been appended.
    const auto* base = static_cast<const nk_byte*>(nk_buffer_memory_const(canvas.base));
    try {
        for (nk_size pos = canvas.begin; pos < canvas.end; ) {
            const auto* cmd = reinterpret_cast<const nk_command*>(base + pos);
            if (cmd->next <= pos || cmd->next > canvas.end)
                throw std::runtime_error("[GUI] Invalid drawing command");
            surface.draw(cmd,sprites);
            pos = cmd->next;
        }
    } catch (...) {
        bufstate::mark_cpu_write(target);
        throw;
    }
    bufstate::mark_cpu_write(target);
}

}  // namespace visiong::gui::render
