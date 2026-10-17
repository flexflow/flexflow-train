#include "kernels/attention_kernels_cpu.h"
#include "kernels/accessors_are_approximately_equal.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("attention_cpu_forward_kernel") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR query = create_3d_accessor_r_with_contents<float>(
        {
            {
                {0.3, 0.3, 0.6, 0.8},
                {0.2, 0.1, 0.5, 0.05},
                {0.1, 0.2, -0.2, -0.3},
            },
            {
                {0.9, -0.9, 0.0, -0.4},
                {-0.5, 0.6, -0.9, 0.5},
                {0.2, 0.8, 0.0, 0.2},
            },
        },
        cpu_allocator);

    GenericTensorAccessorR key = create_3d_accessor_r_with_contents<float>(
        {
            {
                {0.1, 0.4},
                {0.6, 0.1},
                {-0.2, 0.3},
            },
            {
                {0.0, 0.3},
                {-1.0, 0.0},
                {-0.9, -0.6},
            },
        },
        cpu_allocator);

    GenericTensorAccessorR value = create_3d_accessor_r_with_contents<float>(
        {
            {
                {0.7, -0.5, -0.3, 0.3, 0.4, 0.0},
                {-0.1, 0.1, -0.1, 0.8, -0.6, 0.3},
                {0.0, 0.2, -0.4, 0.2, -0.7, -0.8},
            },
            {
                {-0.8, -0.1, -0.4, -0.6, -0.1, 1.0},
                {0.3, 0.8, -0.7, 1.0, -0.6, 1.0},
                {0.9, 0.8, -0.1, -0.7, -0.6, 0.5},
            },
        },
        cpu_allocator);

    GenericTensorAccessorR weights = create_1d_accessor_w_with_contents<float>(
        {
            // qproj
            0.2,
            0.3,
            -0.2,
            0.7,
            0.4,
            -0.9,
            0.2,
            -0.2,
            -0.1,
            -0.4,
            -0.4,
            -0.5,
            0.4,
            0.3,
            0.9,
            0.2,
            // kproj
            0.2,
            -1.0,
            -0.6,
            0.6,
            1.0,
            0.6,
            -0.7,
            -0.3,
            // vproj
            -0.5,
            -0.9,
            0.8,
            -0.3,
            0.0,
            -0.8,
            0.7,
            -0.9,
            -0.8,
            -0.3,
            0.6,
            0.5,
            0.3,
            -0.9,
            -0.6,
            0.7,
            -0.1,
            0.8,
            0.2,
            -0.6,
            -1.0,
            1.0,
            0.1,
            1.0,
            // oproj
            -0.2,
            0.6,
            0.1,
            0.1,
            0.1,
            1.0,
            -0.2,
            0.2,
            -0.3,
            0.5,
            -0.9,
            -0.2,
            -0.2,
            -0.5,
            -0.4,
            -0.7,
        },
        cpu_allocator);

    GenericTensorAccessorR input_bias =
        create_1d_accessor_w_with_contents<float>(
            {
                // qbias
                1.0,
                0.3,
                -0.4,
                0.6,
                // kbias
                0.0,
                -0.3,
                -0.3,
                -0.2,
                // vbias
                0.5,
                -0.8,
                0.4,
                0.3,
            },
            cpu_allocator);

    GenericTensorAccessorR output_bias =
        create_1d_accessor_w_with_contents<float>(
            {
                -0.1,
                -0.3,
                -0.7,
                0.2,
            },
            cpu_allocator);

    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/4_p,
        /*num_heads=*/2_p,
        /*kdim=*/2_p,
        /*vdim=*/6_p,
        /*dropout=*/0.0f,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape output_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                2_p,
                3_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

    GenericTensorAccessorW result =
        create_random_filled_accessor_w(output_shape, cpu_allocator);

    attention_cpu_forward_kernel(
        /*attrs=*/attrs,
        /*query=*/query,
        /*key=*/key,
        /*value=*/value,
        /*weights=*/weights,
        /*input_bias=*/input_bias,
        /*output_bias=*/output_bias,
        /*output=*/result);

    // values from pytorch's MultiheadAttention
    GenericTensorAccessorR correct = create_3d_accessor_r_with_contents<float>(
        {
            {
                {-0.5381808280944824,
                 -1.1589574813842773,
                 -1.900921106338501,
                 -0.08767051994800568},
                {-0.4993583858013153,
                 -1.1054606437683105,
                 -1.9760282039642334,
                 -0.21398194134235382},
                {-0.4785628020763397,
                 -1.1052592992782593,
                 -2.084902763366699,
                 -0.3304761052131653},
            },
            {
                {-0.0933627188205719,
                 -1.0613963603973389,
                 -1.7007596492767334,
                 -0.34395742416381836},
                {-0.11602629721164703,
                 -1.0064175128936768,
                 -1.7267508506774902,
                 -0.38288164138793945},
                {-0.12665945291519165,
                 -1.0119283199310303,
                 -1.6481798887252808,
                 -0.30222588777542114},
            },
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_approximately_equal(result, correct),
                  check_kv("result", format_accessor_w_contents(result)));
  }
}
