// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project


#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <jpeglib.h>

struct frame_error {
    struct jpeg_error_mgr base;
    jmp_buf jump;
};

static void fail_decode(j_common_ptr common) {
    struct frame_error *error = (struct frame_error *)common->err;
    longjmp(error->jump, 1);
}

static void reject_warning(j_common_ptr common, int level) {
    if (level < 0) {
        fail_decode(common);
    }
}

int decode_duplex_jpeg_rgb(
    const uint8_t *encoded, size_t encoded_size, uint8_t *rgb, size_t rgb_size,
    size_t width, size_t height
) {
    if (encoded == NULL || rgb == NULL || encoded_size < 2 || encoded_size > ULONG_MAX ||
        encoded[0] != 0xff || encoded[1] != 0xd8 || width == 0 || height == 0 ||
        width > 4096 || height > 4096 || rgb_size != width * height * 3) {
        return 0;
    }

    struct jpeg_decompress_struct *decoder = calloc(1, sizeof(*decoder));
    if (decoder == NULL) {
        return 0;
    }
    struct frame_error error;
    decoder->err = jpeg_std_error(&error.base);
    error.base.error_exit = fail_decode;
    error.base.emit_message = reject_warning;
    int success = 0;
    if (!setjmp(error.jump)) {
        jpeg_create_decompress(decoder);
        jpeg_mem_src(decoder, encoded, (unsigned long)encoded_size);
        if (jpeg_read_header(decoder, TRUE) == JPEG_HEADER_OK &&
            decoder->saw_JFIF_marker && !decoder->progressive_mode &&
            decoder->data_precision == 8 && decoder->num_components == 3 &&
            decoder->jpeg_color_space == JCS_YCbCr &&
            decoder->image_width == width && decoder->image_height == height) {
            decoder->out_color_space = JCS_EXT_RGB;
            if (jpeg_start_decompress(decoder) && decoder->output_width == width &&
                decoder->output_height == height && decoder->output_components == 3) {
                while (decoder->output_scanline < height) {
                    JSAMPROW rows[16];
                    JDIMENSION count = 0;
                    for (; count < 16 && decoder->output_scanline + count < height; ++count) {
                        rows[count] = rgb + (decoder->output_scanline + count) * width * 3;
                    }
                    if (jpeg_read_scanlines(decoder, rows, count) == 0) {
                        fail_decode((j_common_ptr)decoder);
                    }
                }
                success = jpeg_finish_decompress(decoder);
            }
        }
    }
    if (decoder->mem != NULL) {
        jpeg_destroy_decompress(decoder);
    }
    free(decoder);
    return success != 0;
}
