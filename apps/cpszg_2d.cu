#include "sz_cp_preserve_utils.hpp"
#include "sz_def.hpp"
#include "sz_compression_utils.hpp"
#include "sz3_utils.hpp"
#include "utils.hpp"
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cub/device/device_scan.cuh>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>
#include <thrust/transform.h>
#include <thrust/sequence.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/count.h>
#include <thrust/scan.h>
#include "kernel/lrz/lproto.hh"
#include "lorenzo_tile_dim.h"
#include "fused_ebzero_kernel.cuh"
#include "cucpsz_2d_format.hpp"
#include "gpu_ans_bridge.hpp"
#include "gpu_huffman_bridge.hpp"
#include "gpu_lz4_bridge.hpp"
#include "gpu_zstd_bridge.hpp"

using namespace std;

#define BLOCKSIZE_X 32 //default32
#define BLOCKSIZE_Y 16 //default16
#define NUM_PRE_THREAD 4
#define RADIUS 4096

template<typename T>
struct ReplaceZero {
    T replace_num;
    
    __host__ __device__
    ReplaceZero(T replace_num) : replace_num(replace_num) {}

    __host__ __device__
    T operator()(T x) const {
        return (x == 0) ? replace_num : x;
    }
};

template<typename T>
struct ReplaceLessThreshold {
    T replace_num;
    T threshold;

    __host__ __device__
    ReplaceLessThreshold(T replace_num, T threshold)
        : replace_num(replace_num), threshold(threshold) {}

    __host__ __device__
    T operator()(T x) const {
        return (x <= threshold) ? replace_num : x;
    }
};

template<typename T>
struct IsZero {
    __host__ __device__
    IsZero() {}

    __host__ __device__
    bool operator()(T x) const {
        return x == 0;
    }
};

template<typename T>
struct IsLessThreshold {
    T threshold;

    __host__ __device__
    IsLessThreshold(T threshold) : threshold(threshold) {}

    __host__ __device__
    bool operator()(T x) const {
        return x <= threshold;
    }
};



struct OtData {
    float* val;
    uint32_t* idx;
    uint32_t* num;
    uint32_t* h_num;
};

void allocOtData(OtData& data, size_t size) {
    cudaMalloc(&data.val, size * sizeof(float));
    cudaMalloc(&data.idx, size * sizeof(uint32_t));
    cudaMalloc(&data.num, sizeof(uint32_t));
    cudaMallocHost(&data.h_num, sizeof(uint32_t));
    cudaMemset(data.num, 0, sizeof(uint32_t));
    *data.h_num = 0;
}

void freeOtData(OtData& data) {
    cudaFree(data.val);
    cudaFree(data.idx);
    cudaFree(data.num);
    cudaFreeHost(data.h_num);
}


template<typename T>
[[nodiscard]] constexpr inline T max_eb_to_keep_sign_2d_offline_2(const T volatile u0, const T volatile u1, const int degree=2){
    T positive = 0;
    T negative = 0;
    accumulate_2d(u0, positive, negative);
    accumulate_2d(u1, positive, negative);
    return max_eb_to_keep_sign(positive, negative, degree);
}

template<typename T>
[[nodiscard]] constexpr inline T gpu_max_eb_to_keep_sign_2d_offline_2_degree2(const T u0, const T u1){
    //if(value >= 0) positive += value;
	// else negative += - value;
    T positive = (u0>=0 ? u0 : 0) + (u1>=0? u1 : 0);
    T negative = (u0<0 ? -u0 : 0) + (u1<0? -u1 : 0);
    T P = sqrt(positive);
    T N = sqrt(negative);
    return fabs(P - N)/(P + N);
}

template<typename T>
[[nodiscard]] constexpr inline T max_eb_to_keep_sign_2d_offline_4(const T volatile u0, const T volatile u1, const T volatile u2, const T volatile u3, const int degree=2){
    T positive = 0;
    T negative = 0;
    accumulate_2d(u0, positive, negative);
    accumulate_2d(u1, positive, negative);
    accumulate_2d(u2, positive, negative);
    accumulate_2d(u3, positive, negative);
    return max_eb_to_keep_sign(positive, negative, degree);
}

template<typename T>
[[nodiscard]] constexpr inline T gpu_max_eb_to_keep_sign_2d_offline_4_degree2(const T u0, const T u1, const T u2, const T u3){
    T positive = (u0>=0 ? u0 : 0) + (u1>=0? u1 : 0) + (u2>=0 ? u2 : 0) + (u3>=0? u3 : 0);
    T negative = (u0<0 ? -u0 : 0) + (u1<0? -u1 : 0) + (u2<0 ? -u2 : 0) + (u3<0? -u3 : 0);
    T P = sqrt(positive);
    T N = sqrt(negative);
    return fabs(P - N)/(P + N);
}


template<typename T>
[[nodiscard]] constexpr inline double max_eb_to_keep_position_and_type(const T volatile u0, const T volatile u1, const T volatile u2, const T volatile v0, const T volatile v1, const T volatile v2)
{	
    T u0v1 = u0 * v1;
    T u1v0 = u1 * v0;
    T u0v2 = u0 * v2;
    T u2v0 = u2 * v0;
    T u1v2 = u1 * v2;
    T u2v1 = u2 * v1;
    T det = u0v1 - u1v0 + u1v2 - u2v1 + u2v0 - u0v2;
    T eb = 0;
    if(det != 0){
        bool f1 = (det / (u2v0 - u0v2) >= 1);//u0v1 - u1v0 + u1v2 - u2v1>=0
        bool f2 = (det / (u1v2 - u2v1) >= 1);//u0v1 - u1v0 + u2v0 - u0v2>=0
        bool f3 = (det / (u0v1 - u1v0) >= 1);//u1v2 - u2v1 + u2v0 - u0v2>=0
        if(f1 && f2 && f3){
            eb=0;
        }
        else{
            // no critical point
            eb = 0;
            if(!f1){
                T eb_cur = MINF(max_eb_to_keep_sign_2d_offline_2(u2v0, -u0v2), max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u1v2, -u2v1));
                // double eb_cur = MINF(max_eb_to_keep_sign_2(u2, u0, v2, v0), max_eb_to_keep_sign_4(u0, u1, u2, v0, v1, v2));
                eb = MAX(eb, eb_cur);
            }
            if(!f2){
                T eb_cur = MINF(max_eb_to_keep_sign_2d_offline_2(u1v2, -u2v1), max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u2v0, -u0v2));
                // double eb_cur = MINF(max_eb_to_keep_sign_2(u1, u2, v1, v2), max_eb_to_keep_sign_4(u2, u0, u1, v2, v0, v1));
                eb = MAX(eb, eb_cur);
            }
            if(!f3){
                T eb_cur = MINF(max_eb_to_keep_sign_2d_offline_2(u0v1, -u1v0), max_eb_to_keep_sign_2d_offline_4(u1v2, -u2v1, u2v0, -u0v2));
                // double eb_cur = MINF(max_eb_to_keep_sign_2(u0, u1, v0, v1), max_eb_to_keep_sign_4(u1, u2, u0, v1, v2, v0));
                eb = MAX(eb, eb_cur);
            }
            // eb = MINF(eb, DEFAULT_EB);
        }
    }
    return eb;
}

template<typename T>
[[nodiscard]] constexpr inline double gpu_max_eb_to_keep_position_and_type(const T u0, const T u1, const T u2, const T v0, const T v1, const T v2)
{
    auto gpu_minf = [](auto a, auto b) -> T{ return (a<b)?a:b; };
#define U0V1 u0*v1
#define U1V0 u1*v0
#define U0V2 u0*v2
#define U2V0 u2*v0
#define U1V2 u1*v2
#define U2V1 u2*v1
    T det = U0V1 - U1V0 + U1V2 - U2V1 + U2V0 - U0V2;
    T eb = 0;
    if(det != 0)
    {   
        T d1 = U2V0 - U0V2;
        T d2 = U1V2 - U2V1;
        T d3 = U0V1 - U1V0;
        bool f1 = (det / d1 >= T(1));
        bool f2 = (det / d2 >= T(1));
        bool f3 = (det / d3 >= T(1)); 
        if(!f1){
            T pos1 = (U2V0 >= 0 ? U2V0 : 0) + ((-U0V2) >= 0 ? (-U0V2) : 0);
            T neg1 = (U2V0 < 0 ? -U2V0 : 0) + ((-U0V2) < 0 ? U0V2 : 0);
            T P1 = sqrt(pos1);
            T N1 = sqrt(neg1);
            T res1 = fabs(P1 - N1) / (P1 + N1);

            T pos2 = (U0V1 >= 0 ? U0V1 : 0) + ((-U1V0) >= 0 ? (-U1V0) : 0) + (U1V2 >= 0 ? U1V2 : 0) + ((-U2V1) >= 0 ? (-U2V1) : 0);
            T neg2 = (U0V1 < 0 ? -U0V1 : 0) + ((-U1V0) < 0 ? U1V0 : 0) + (U1V2 < 0 ? -U1V2 : 0) + ((-U2V1) < 0 ? U2V1 : 0);
            T P2 = sqrt(pos2);
            T N2 = sqrt(neg2);
            T res2 = fabs(P2 - N2) / (P2 + N2);
            T eb_cur = gpu_minf(res1, res2);

            eb = MAX(eb, eb_cur);
        }
        if(!f2){
            T pos1 = (U1V2 >= 0 ? U1V2 : 0) + ((-U2V1) >= 0 ? (-U2V1) : 0);
            T neg1 = (U1V2 < 0 ? -U1V2 : 0) + ((-U2V1) < 0 ? U2V1 : 0);
            T P1 = sqrt(pos1);
            T N1 = sqrt(neg1);
            T res1 = fabs(P1 - N1) / (P1 + N1);

            T pos2 = (U0V1 >= 0 ? U0V1 : 0) + ((-U1V0) >= 0 ? (-U1V0) : 0) + (U2V0 >= 0 ? U2V0 : 0) + ((-U0V2) >= 0 ? (-U0V2) : 0);
            T neg2 = (U0V1 < 0 ? -U0V1 : 0) + ((-U1V0) < 0 ? U1V0 : 0) + (U2V0 < 0 ? -U2V0 : 0) + ((-U0V2) < 0 ? U0V2 : 0);
            T P2 = sqrt(pos2);
            T N2 = sqrt(neg2);
            T res2 = fabs(P2 - N2) / (P2 + N2);
            T eb_cur = gpu_minf(res1, res2);
            
            eb = MAX(eb, eb_cur);
        }
        if(!f3){
            T pos1 = (U0V1 >= 0 ? U0V1 : 0) + ((-U1V0) >= 0 ? (-U1V0) : 0);
            T neg1 = (U0V1 < 0 ? -U0V1 : 0) + ((-U1V0) < 0 ? U1V0 : 0);
            T P1 = sqrt(pos1);
            T N1 = sqrt(neg1);
            T res1 = fabs(P1 - N1) / (P1 + N1);

            T pos2 = (U1V2 >= 0 ? U1V2 : 0) + ((-U2V1) >= 0 ? (-U2V1) : 0) + (U2V0 >= 0 ? U2V0 : 0) + ((-U0V2) >= 0 ? (-U0V2) : 0);
            T neg2 = (U1V2 < 0 ? -U1V2 : 0) + ((-U2V1) < 0 ? U2V1 : 0) + (U2V0 < 0 ? -U2V0 : 0) + ((-U0V2) < 0 ? U0V2 : 0);
            T P2 = sqrt(pos2);
            T N2 = sqrt(neg2);
            T res2 = fabs(P2 - N2) / (P2 + N2);
            T eb_cur = gpu_minf(res1, res2);

            eb = MAX(eb, eb_cur);
        }
        eb = gpu_minf(eb, 1);
    }
    return eb;
}

//version 2, single thread muti-compute 32*32 data map to 32*8
template <typename T, typename Eq2 = uint16_t, int TileDim_X = BLOCKSIZE_X, int TileDim_Y = BLOCKSIZE_Y>
__global__ void derive_eb_offline_v2(
        const T* __restrict__ dU, const T* __restrict__ dV,
        Eq2* __restrict eq_dEb_U, Eq2* __restrict eq_dEb_V,
        int r1, int r2, T max_pwr_eb){
    __shared__ T buf_U[TileDim_Y][TileDim_X+1];
    __shared__ T buf_V[TileDim_Y][TileDim_X+1];
    __shared__ T per_cell_eb_L[TileDim_Y][TileDim_X+1];
    __shared__ T per_cell_eb_U[TileDim_Y][TileDim_X+1];
    __shared__ T buf_eb[TileDim_Y][TileDim_X+1];  
    int row = blockIdx.y * (blockDim.y-2) + threadIdx.y; // global row index
    int col = blockIdx.x * (blockDim.x-2) + threadIdx.x; // global col index
    int localRow = threadIdx.y; // local row index
    int localCol = threadIdx.x; // local col index
    //#define localRow threadIdx.y
    //#define localCol threadIdx.x

    T localmin = max_pwr_eb;

    // load data from global memory to shared memory
    if(row < r1 && col < r2){
        buf_U[localRow][localCol] = dU[row * r2 + col];
        buf_V[localRow][localCol] = dV[row * r2 + col];
    }
    __syncthreads();
    
    if(localRow<TileDim_Y-1 && localCol<TileDim_X-1){
        per_cell_eb_U[localRow][localCol] = gpu_max_eb_to_keep_position_and_type(buf_U[localRow][localCol], buf_U[localRow][localCol+1], buf_U[localRow+1][localCol+1],
            buf_V[localRow][localCol], buf_V[localRow][localCol+1], buf_V[localRow+1][localCol+1]);
        per_cell_eb_L[localRow][localCol] = gpu_max_eb_to_keep_position_and_type(buf_U[localRow][localCol], buf_U[localRow+1][localCol], buf_U[localRow+1][localCol+1],
            buf_V[localRow][localCol], buf_V[localRow+1][localCol], buf_V[localRow+1][localCol+1]);
    }
    __syncthreads();

    if(localRow<TileDim_Y-2 && localCol<TileDim_X-2)
    {
        auto temp = per_cell_eb_U[localRow][localCol];
        localmin = min(localmin, temp);
        temp =  per_cell_eb_L[localRow][localCol];
        localmin = min(localmin, temp);
        temp =  per_cell_eb_U[localRow+1][localCol];
        localmin = min(localmin, temp);
        temp = per_cell_eb_L[localRow][localCol+1];
        localmin = min(localmin, temp);
        temp = per_cell_eb_U[localRow+1][localCol+1];
        localmin = min(localmin, temp);
        temp = per_cell_eb_L[localRow+1][localCol+1];
        localmin = min(localmin, temp);
        buf_eb[localRow][localCol] = localmin;
    }
    __syncthreads();

    /*
    //For centeral part bug_check
    if (localRow<TileDim_Y-1 && localCol<TileDim_X-1 && row*r2+col == 24508) {
        buf_eb[localRow][localCol] = min(per_cell_eb_U[localRow][localCol], per_cell_eb_L[localRow][localCol]);
        printf("buf_eb[%d][%d]: %.4f\n", localRow, localCol, buf_eb[localRow][localCol]);

        buf_eb[localRow][localCol] = min(buf_eb[localRow][localCol], per_cell_eb_U[localRow + 1][localCol]);
        printf("buf_eb[%d][%d] after U[%d+1][%d]: %.4f\n", localRow, localCol, localRow, localCol, buf_eb[localRow][localCol]);

        buf_eb[localRow][localCol] = min(buf_eb[localRow][localCol], per_cell_eb_L[localRow][localCol + 1]);
        printf("buf_eb[%d][%d] after L[%d][%d+1]: %.4f\n", localRow, localCol, localRow, localCol, buf_eb[localRow][localCol]);

        buf_eb[localRow][localCol] = min(buf_eb[localRow][localCol], per_cell_eb_U[localRow + 1][localCol + 1]);
        printf("buf_eb[%d][%d] after U[%d+1][%d+1]: %.4f\n", localRow, localCol, localRow, localCol, buf_eb[localRow][localCol]);

        buf_eb[localRow][localCol] = min(buf_eb[localRow][localCol], per_cell_eb_L[localRow + 1][localCol + 1]);
        printf("buf_eb[%d][%d] after L[%d+1][%d+1]: %.4f\n", localRow, localCol, localRow, localCol, buf_eb[localRow][localCol]);

        // 打印每个相关变量的值
        printf("Variables:\n");
        printf("row: %d, col: %d\n", row, col);
        printf("localRow: %d, localCol: %d\n", localRow, localCol);
        printf("per_cell_eb_U[%d][%d]: %.4f\n", localRow, localCol, per_cell_eb_U[localRow][localCol]);
        printf("per_cell_eb_L[%d][%d]: %.4f\n", localRow, localCol, per_cell_eb_L[localRow][localCol]);
        printf("per_cell_eb_U[%d+1][%d]: %.4f\n", localRow, localCol, per_cell_eb_U[localRow + 1][localCol]);
        printf("per_cell_eb_L[%d][%d+1]: %.4f\n", localRow, localCol, per_cell_eb_L[localRow][localCol + 1]);
        printf("per_cell_eb_U[%d+1][%d+1]: %.4f\n", localRow, localCol, per_cell_eb_U[localRow + 1][localCol + 1]);
        printf("per_cell_eb_L[%d+1][%d+1]: %.4f\n", localRow, localCol, per_cell_eb_L[localRow + 1][localCol + 1]);
    }
    __syncthreads();
    */

    if(row<r1-2 && col<r2-2 && localRow<TileDim_Y-2 && localCol<TileDim_X-2)
    {
        T threshold = (T)(1.0 / (1 << 20));
        int id;
        auto temp = buf_eb[localRow][localCol] * fabs(buf_U[localRow+1][localCol+1]);
        if(temp <= threshold){
            temp = 0;
            id = 0;
        }
        if(temp > threshold){
            id = log2(temp / threshold)/2.0;
            temp = (T)(1ULL << (2 * id)) * threshold;
        }

        eq_dEb_U[(row+1) * r2 + (col+1)] = id;

        temp = buf_eb[localRow][localCol] * fabs(buf_V[localRow+1][localCol+1]);
        if(temp <= threshold){
            temp = 0;
            id = 0;
        }
        if(temp > threshold){
            id = log2(temp / threshold)/2.0;
            temp = (T)(1ULL << (2 * id)) * threshold;
        }

        eq_dEb_V[(row+1) * r2 + (col+1)] = id;
        
        // if((row+1)*r2 + (col+1) == 24509){
        //     printf("dEB_U:%f, eq_dEb_U:%d, dEB_V:%f, eq_dEb_V:%d\n", 
        //         dEb_U[(row+1) * r2 + (col+1)], eq_dEb_U[(row+1) * r2 + (col+1)], 
        //         dEb_V[(row+1) * r2 + (col+1)], eq_dEb_V[(row+1) * r2 + (col+1)]);
        // }
    }
    __syncthreads();

    if((row == 0 || col ==0 || row==r1-1 || col == r2-1)&&(row<r1-1 && col<r2-1)){
        eq_dEb_U[row * r2 + col] = 0;
        eq_dEb_V[row * r2 + col] = 0;
    }
    __syncthreads();
}

//version 3, single thread muti-compute 32*32 data map to 32*8
template <typename T, typename Eq2 = uint16_t, int TileDim_X = BLOCKSIZE_X, int TileDim_Y = BLOCKSIZE_Y>
__global__ void derive_eb_offline_v3(
        const T* __restrict__ dU, const T* __restrict__ dV,
        Eq2* __restrict eq_dEb_U, Eq2* __restrict eq_dEb_V,
        int r1, int r2, T max_pwr_eb){
    constexpr auto YSEQ = TileDim_X / TileDim_Y;
    __shared__ T buf_U[TileDim_Y * YSEQ][TileDim_X+1];
    __shared__ T buf_V[TileDim_Y * YSEQ][TileDim_X+1];
    __shared__ T per_cell_eb_L[TileDim_Y * YSEQ][TileDim_X+1];
    __shared__ T per_cell_eb_U[TileDim_Y * YSEQ][TileDim_X+1];  
    __shared__ T buf_eb[TileDim_Y * YSEQ][TileDim_X+1]; 
    //int row = blockIdx.y * (YSEQ * blockDim.y - 2) + threadIdx.y * YSEQ; // global row index
    //int col = blockIdx.x * (blockDim.x-2) + threadIdx.x; // global col index
#define row (blockIdx.y * (YSEQ * blockDim.y - 2) + threadIdx.y * YSEQ + i)
#define col blockIdx.x * (blockDim.x-2) + threadIdx.x
    //int localRow = threadIdx.y; // local row index
    //int localCol = threadIdx.x; // local col index
#define localRow (threadIdx.y*YSEQ + i)
#define localCol threadIdx.x

    for (int i = 0; i < YSEQ; i++)
    {
        buf_eb[localRow][localCol] = max_pwr_eb;
    }
    __syncthreads();

    // load data from global memory to shared memory
    for (int i = 0; i < YSEQ; i++)
        {
        if(row < r1 && col < r2){
            buf_U[localRow][localCol] = dU[row * r2 + col];
            buf_V[localRow][localCol] = dV[row * r2 + col];
        }
    }
    __syncthreads();

    for (int i = 0; i < YSEQ; i++)
    {
        if(localRow<YSEQ*TileDim_Y-1 && localCol<TileDim_X-1){
            per_cell_eb_U[localRow][localCol] = gpu_max_eb_to_keep_position_and_type(buf_U[localRow][localCol], buf_U[localRow][localCol+1], buf_U[localRow+1][localCol+1],
                buf_V[localRow][localCol], buf_V[localRow][localCol+1], buf_V[localRow+1][localCol+1]);
            per_cell_eb_L[localRow][localCol] = gpu_max_eb_to_keep_position_and_type(buf_U[localRow][localCol], buf_U[localRow+1][localCol], buf_U[localRow+1][localCol+1],
                buf_V[localRow][localCol], buf_V[localRow+1][localCol], buf_V[localRow+1][localCol+1]);
        }
        
    }
    __syncthreads();

    T localmin;
    for (int i = 0; i < YSEQ; i++)
    {
        if(localRow<YSEQ*TileDim_Y-2 && localCol<TileDim_X-2)
        {
            localmin = buf_eb[localRow][localCol];
            auto temp = per_cell_eb_U[localRow][localCol];
            localmin = min(localmin, temp);
            temp =  per_cell_eb_L[localRow][localCol];
            localmin = min(localmin, temp);
            temp =  per_cell_eb_U[localRow+1][localCol];
            localmin = min(localmin, temp);
            temp = per_cell_eb_L[localRow][localCol+1];
            localmin = min(localmin, temp);
            temp = per_cell_eb_U[localRow+1][localCol+1];
            localmin = min(localmin, temp);
            temp = per_cell_eb_L[localRow+1][localCol+1];
            localmin = min(localmin, temp);
            buf_eb[localRow][localCol] = localmin;
        }
    }
    __syncthreads();

    for (int i = 0; i < YSEQ; i++)
    {
        if(row<r1-2 && col<r2-2 && localRow<YSEQ*TileDim_Y-2 && localCol<TileDim_X-2)
        {
            T threshold = (T)(1.0 / (1 << 20));
            int id;
            auto temp = buf_eb[localRow][localCol] * fabs(buf_U[localRow+1][localCol+1]);
            if(temp <= threshold){
                temp = 0;
                id = 0;
            }
            if(temp > threshold){
                id = log2(temp / threshold)/2.0;
                temp = (T)(1ULL << (2 * id)) * threshold;
            }

            eq_dEb_U[(row+1) * r2 + (col+1)] = id;

            temp = buf_eb[localRow][localCol] * fabs(buf_V[localRow+1][localCol+1]);
            if(temp <= threshold){
                temp = 0;
                id = 0;
            }
            if(temp > threshold){
                id = log2(temp / threshold)/2.0;
                temp = (T)(1ULL << (2 * id)) * threshold;
            }

            eq_dEb_V[(row+1) * r2 + (col+1)] = id;
            
            // if((row+1)*r2 + (col+1) == 24509){
            //     printf("dEB_U:%f, eq_dEb_U:%d, dEB_V:%f, eq_dEb_V:%d\n", 
            //         dEb_U[(row+1) * r2 + (col+1)], eq_dEb_U[(row+1) * r2 + (col+1)], 
            //         dEb_V[(row+1) * r2 + (col+1)], eq_dEb_V[(row+1) * r2 + (col+1)]);
            // }
        }
    }
    __syncthreads();

    for (int i = 0; i < YSEQ; i++)
    {
        if((row == 0 || col ==0 || row==r1-1 || col == r2-1)&&(row<r1-1 && col<r2-1)){
            eq_dEb_U[row * r2 + col] = 0;
            eq_dEb_V[row * r2 + col] = 0;
        }
    }
}

template <typename Eq2>
static void copy_tile_eb_payloads(
    const Eq2* d_tile_U, const Eq2* d_tile_V,
    size_t tile_count,
    uint8_t*& h_tile_U, uint8_t*& h_tile_V,
    size_t& tile_bytes_U, size_t& tile_bytes_V)
{
    tile_bytes_U = tile_count * sizeof(Eq2);
    tile_bytes_V = tile_count * sizeof(Eq2);

    h_tile_U = new uint8_t[tile_bytes_U ? tile_bytes_U : 1];
    h_tile_V = new uint8_t[tile_bytes_V ? tile_bytes_V : 1];
    cudaMemcpy(h_tile_U, d_tile_U, tile_bytes_U, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tile_V, d_tile_V, tile_bytes_V, cudaMemcpyDeviceToHost);
}

// Header is naturally padded to 96 bytes on the current ABI.
// File layout after header:
//   [payload 0: HF eq_U]
//   [payload 1: HF eq_V]
//   [payload 2: HF eq_dEb_U for row1d, raw per-tile eq_dEb_U for tile variant]
//   [payload 3: HF eq_dEb_V for row1d, raw per-tile eq_dEb_V for tile variant]
//   [ot_idx_U: ot_count_U * 4 bytes]
//   [ot_val_U: ot_count_U * 4 bytes]
//   [zeroeb_mask_U: ceil(n/32) * 4 bytes if zeroeb_count_U > 0]
//   [zeroeb_val_U: zeroeb_count_U * 4 bytes]
//   [same 4 arrays for V, with zero-EB mask instead of zero-EB idx]
// Write the .cucpsz file.
// Per field: ot_idx+ot_val (outlier quant codes for pre-scatter),
//            zeroeb_mask+zeroeb_val (original floats, row-major compact order).
static double write_cucpsz(
    const char* fname,
    size_t r1, size_t r2, float max_pwr_eb,
    uint8_t* hf_blobs[4], size_t hf_lens[4],
    uint32_t ot_count_U,    const uint32_t* ot_idx_U,    const float* ot_val_U,
    uint32_t zeroeb_count_U,const uint8_t* zeroeb_mask_U,const float* zeroeb_val_U,
    uint32_t ot_count_V,    const uint32_t* ot_idx_V,    const float* ot_val_V,
    uint32_t zeroeb_count_V,const uint8_t* zeroeb_mask_V,const float* zeroeb_val_V,
    const uint8_t* land_bitpack, size_t land_bitpack_bytes,
    CucpszCodec codec,
    uint32_t lorenzo_variant, uint32_t lorenzo_tile_dim,
    uint32_t flags = 0)
{
    CucpszHeader hdr{};
    memcpy(hdr.magic, "CUCPSZ\0\0", 8);
    hdr.r1 = r1; hdr.r2 = r2;
    hdr.max_pwr_eb = max_pwr_eb;
    hdr.ot_count_U = ot_count_U;   hdr.ot_count_V = ot_count_V;
    hdr.zeroeb_count_U = zeroeb_count_U; hdr.zeroeb_count_V = zeroeb_count_V;
    hdr.codec = static_cast<uint32_t>(codec);
    for (int i = 0; i < 4; i++) hdr.hf_blob_len[i] = hf_lens[i];
    hdr.land_bitpack_bytes = land_bitpack_bytes;
    hdr.lorenzo_variant = lorenzo_variant;
    hdr.lorenzo_tile_dim = lorenzo_tile_dim;
    hdr.flags = flags;

    using IoClock = std::chrono::steady_clock;
    double write_seconds = 0.0;
    auto io_start = IoClock::now();
    FILE* f = fopen(fname, "wb");
    write_seconds += std::chrono::duration<double>(IoClock::now() - io_start).count();
    if (!f) {
        fprintf(stderr, "Cannot open %s for writing\n", fname);
        return -1.0;
    }
    bool write_ok = true;
    auto timed_fwrite = [&](const void* data, size_t item_size, size_t count) {
        if (count == 0) return;
        auto start = IoClock::now();
        size_t written = fwrite(data, item_size, count, f);
        write_seconds += std::chrono::duration<double>(IoClock::now() - start).count();
        if (written != count) write_ok = false;
    };
    timed_fwrite(&hdr, sizeof(hdr), 1);

    size_t zeroeb_mask_bytes_U = zeroeb_count_U ? bitmask_word_bytes(r1 * r2) : 0;
    size_t zeroeb_mask_bytes_V = zeroeb_count_V ? bitmask_word_bytes(r1 * r2) : 0;
    size_t total_bytes = sizeof(hdr) + land_bitpack_bytes;
    for (int i = 0; i < 4; i++) total_bytes += hf_lens[i];
    total_bytes += ot_count_U * (sizeof(uint32_t) + sizeof(float)) + zeroeb_mask_bytes_U + zeroeb_count_U * sizeof(float);
    total_bytes += ot_count_V * (sizeof(uint32_t) + sizeof(float)) + zeroeb_mask_bytes_V + zeroeb_count_V * sizeof(float);
    auto pct = [&](size_t bytes) { return bytes * 100.0 / total_bytes; };

    const char* payload_names[4] = {
        "eq_U",
        "eq_V",
        lorenzo_variant == 1u ? "tile_dEb_U" : "eq_dEb_U",
        lorenzo_variant == 1u ? "tile_dEb_V" : "eq_dEb_V"
    };
    for (int i = 0; i < 4; i++) {
        timed_fwrite(hf_blobs[i], 1, hf_lens[i]);
        printf("  payload %-10s : %zu bytes (%.1f%%)\n", payload_names[i], hf_lens[i], pct(hf_lens[i]));
    }

    // Land bitpack (1 bit per element, 1 = U=V=0)
    timed_fwrite(land_bitpack, 1, land_bitpack_bytes);
    printf("  land bitpack       : %zu bytes (%.1f%%)\n", land_bitpack_bytes, pct(land_bitpack_bytes));

    // U: outlier indices+values, then zeroeb mask+original_floats
    timed_fwrite(ot_idx_U, sizeof(uint32_t), ot_count_U);
    timed_fwrite(ot_val_U, sizeof(float), ot_count_U);
    timed_fwrite(zeroeb_mask_U, 1, zeroeb_mask_bytes_U);
    timed_fwrite(zeroeb_val_U, sizeof(float), zeroeb_count_U);
    size_t sp_U_bytes = ot_count_U * (sizeof(uint32_t) + sizeof(float)) +
                        zeroeb_mask_bytes_U + zeroeb_count_U * sizeof(float);
    printf("  special U (ot=%u idx/val + zeroeb=%u mask/val): %zu bytes (%.1f%%)\n",
           ot_count_U, zeroeb_count_U, sp_U_bytes, pct(sp_U_bytes));
    printf("    zeroeb U mask    : %zu bytes\n", zeroeb_mask_bytes_U);

    // V
    timed_fwrite(ot_idx_V, sizeof(uint32_t), ot_count_V);
    timed_fwrite(ot_val_V, sizeof(float), ot_count_V);
    timed_fwrite(zeroeb_mask_V, 1, zeroeb_mask_bytes_V);
    timed_fwrite(zeroeb_val_V, sizeof(float), zeroeb_count_V);
    size_t sp_V_bytes = ot_count_V * (sizeof(uint32_t) + sizeof(float)) +
                        zeroeb_mask_bytes_V + zeroeb_count_V * sizeof(float);
    printf("  special V (ot=%u idx/val + zeroeb=%u mask/val): %zu bytes (%.1f%%)\n",
           ot_count_V, zeroeb_count_V, sp_V_bytes, pct(sp_V_bytes));
    printf("    zeroeb V mask    : %zu bytes\n", zeroeb_mask_bytes_V);

    printf("  total              : %zu bytes\n", total_bytes);
    auto close_start = IoClock::now();
    if (fclose(f) != 0) write_ok = false;
    write_seconds += std::chrono::duration<double>(IoClock::now() - close_start).count();
    if (!write_ok) {
        fprintf(stderr, "Failed while writing %s\n", fname);
        return -1.0;
    }
    printf("Written %s\n", fname);
    return write_seconds;
}

struct CpCompressDebugOptions {
    bool run_derive_eb = true;
    bool verify_derive_eb = false;
    bool deal_with_land_data = true;
    bool deal_with_ebzero = true;
    bool run_cusz_lorenzo = false;
    bool test_cusz_lorenzo = true;
    bool run_quantization_lorenzo = true;
    bool run_hf = true;
    bool compute_ratio = true;
    bool overall_performance = false;
    bool write_debug_data = false;
    bool max_data = true;
    bool test_rightness = true;
    // When true: uniformize eb per LORENZO_TILE_DIM tile and use the
    // parallel prefix-sum tile Lorenzo instead of sequential row1d.
    // Trades some compression ratio for ~8x Lorenzo speedup.
    bool use_tile_uniform_eb = true;
};

extern "C" void run_gpu_huffman_u1_arrays(
    uint8_t* eq_U, uint8_t* eq_V, uint8_t* eq_dEb_U, uint8_t* eq_dEb_V,
    size_t n, void* stream,
    size_t out_lens[4], float out_encode_ms[4], float out_decode_ms[4],
    uint8_t* out_h_blobs[4]);

extern "C" void hf_u1_decode_from_blob(
    uint8_t* h_blob, size_t blob_len, size_t n,
    uint8_t* d_decoded, void* stream);

extern "C" void run_gpu_huffman_u2_u1_arrays(
    uint16_t* eq_U, uint16_t* eq_V,
    uint8_t* eq_dEb_U, uint8_t* eq_dEb_V,
    size_t n, void* stream,
    size_t out_lens[4], float out_encode_ms[4], float out_decode_ms[4],
    uint8_t* out_h_blobs[4]);

extern "C" void run_gpu_huffman_u2_arrays(
    uint16_t* eq_U, uint16_t* eq_V,
    size_t n, void* stream,
    size_t out_lens[2], float out_encode_ms[2], float out_decode_ms[2],
    uint8_t* out_h_blobs[2], float* out_parallel_wall_ms);

extern "C" void run_gpu_huffman_u2_arrays_timed(
    uint16_t* eq_U, uint16_t* eq_V,
    size_t n, void* stream,
    size_t out_lens[2], float out_encode_ms[2], float out_decode_ms[2],
    uint8_t* out_h_blobs[2], float* out_parallel_wall_ms, float* out_kernel_ms);

extern "C" void run_gpu_huffman_u2_u1_pipelined(
    uint16_t* eq_U, uint16_t* eq_V,
    uint8_t* eq_dEb_U, uint8_t* eq_dEb_V,
    size_t n, void* main_stream, void* bg_stream,
    size_t out_lens[4], float out_encode_ms[4], float out_decode_ms[4],
    uint8_t* out_h_blobs[4]);

extern "C" void hf_u2_decode_from_blob(
    uint8_t* h_blob, size_t blob_len, size_t n,
    uint16_t* d_decoded, void* stream);

template<typename T, typename Eq2>
void verify_derive_eb_cpu_vs_gpu(const T* U, const T* V,
        const Eq2* eq_dEb_U, const Eq2* eq_dEb_V,
        size_t r1, size_t r2, T max_pwr_eb, T threshold) {
    printf("VERIFY_DERIVE_EB\n");
    size_t num_elements = r1 * r2;

    T * eb = (T *) malloc(num_elements * sizeof(T));
    for(int i=0; i<num_elements; i++) eb[i] = max_pwr_eb;
    const T * U_pos = U;
    const T * V_pos = V;
    T * eb_pos = eb;
    const T X_upper[3][2] = {{0, 0}, {1, 0}, {1, 1}};
    const T X_lower[3][2] = {{0, 0}, {0, 1}, {1, 1}};
    const size_t offset_upper[3] = {0, r2, r2+1};
    const size_t offset_lower[3] = {0, 1, r2+1};
    printf("compute CPU eb\n");
    for(int i=0; i<r1-1; i++){
        const T * U_row_pos = U_pos;
        const T * V_row_pos = V_pos;
        T * eb_row_pos = eb_pos;
        for(int j=0; j<r2-1; j++){
            for(int k=0; k<2; k++){
                auto X = (k == 0) ? X_upper : X_lower;
                auto offset = (k == 0) ? offset_upper : offset_lower;
                (void) X;
                T max_cur_eb = max_eb_to_keep_position_and_type(U_row_pos[offset[0]], U_row_pos[offset[1]], U_row_pos[offset[2]],
                    V_row_pos[offset[0]], V_row_pos[offset[1]], V_row_pos[offset[2]]);
                eb_row_pos[offset[0]] = MINF(eb_row_pos[offset[0]], max_cur_eb);
                eb_row_pos[offset[1]] = MINF(eb_row_pos[offset[1]], max_cur_eb);
                eb_row_pos[offset[2]] = MINF(eb_row_pos[offset[2]], max_cur_eb);
            }
            U_row_pos ++;
            V_row_pos ++;
            eb_row_pos ++;
        }
        U_pos += r2;
        V_pos += r2;
        eb_pos += r2;
    }
    printf("compute CPU eb done\n");

    const int base = 4;
    T log2_of_base = log2(base);
    T * eb_u = (T *) malloc(num_elements * sizeof(T));
    T * eb_v = (T *) malloc(num_elements * sizeof(T));
    for(int i=0; i<num_elements; i++){
        eb_u[i] = fabs(U[i]) * eb[i];
        int temp_eb_u = eb_exponential_quantize_2d(eb_u[i], base, log2_of_base, threshold);
        (void) temp_eb_u;
        if(eb_u[i] < threshold) eb_u[i] = 0;
    }
    for(int i=0; i<num_elements; i++){
        eb_v[i] = fabs(V[i]) * eb[i];
        int temp_eb_v = eb_exponential_quantize_2d(eb_v[i], base, log2_of_base, threshold);
        (void) temp_eb_v;
        if(eb_v[i] < threshold) eb_v[i] = 0;
    }

    Eq2 *h_eq_U = (Eq2 *) malloc(num_elements * sizeof(Eq2));
    Eq2 *h_eq_V = (Eq2 *) malloc(num_elements * sizeof(Eq2));
    cudaMemcpy(h_eq_U, eq_dEb_U, num_elements * sizeof(Eq2), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_eq_V, eq_dEb_V, num_elements * sizeof(Eq2), cudaMemcpyDeviceToHost);
    T * eb_u_gpu = (T *) malloc(num_elements * sizeof(T));
    T * eb_v_gpu = (T *) malloc(num_elements * sizeof(T));
    for (size_t i = 0; i < num_elements; i++) {
        eb_u_gpu[i] = h_eq_U[i] == 0 ? (T)0 : (T)(1ULL << (2 * h_eq_U[i])) * threshold;
        eb_v_gpu[i] = h_eq_V[i] == 0 ? (T)0 : (T)(1ULL << (2 * h_eq_V[i])) * threshold;
    }
    double diff = 0.0;
    double maxdiff = 0.0;
    int count=0;
    int maxdiff_index = 0;
    for (int i = 1; i < r1-1; i++){
        for(int j = 1; j < r2-1; j++){
            diff = fabs(eb_u_gpu[i*r2+j] - eb_u[i*r2+j]);
            if(diff > maxdiff)
            {
                maxdiff = diff;
                maxdiff_index = i*r2+j;
            }
            if (diff > std::numeric_limits<T>::epsilon()) {
                count++;
            }
        }
    }
    printf("maxdiff of u: %f, maxdiff_index: %d, error count: %d\n", maxdiff, maxdiff_index, count);
    printf("eb_u_gpu: %f, eb_u: %f\n", eb_u_gpu[maxdiff_index], eb_u[maxdiff_index]);

    diff = 0.0;
    maxdiff = 0.0;
    count=0;
    maxdiff_index = 0;
    for (int i = 1; i < r1-1; i++){
        for(int j = 1; j < r2-1; j++){
            diff = fabs(eb_v_gpu[i*r2+j] - eb_v[i*r2+j]);
            if(diff > maxdiff)
            {
                maxdiff = diff;
                maxdiff_index = i*r2+j;
            }
            if (diff > std::numeric_limits<T>::epsilon()) {
                count++;
            }
        }
    }
    printf("maxdiff of v: %f, maxdiff_index: %d, error count: %d\n", maxdiff, maxdiff_index, count);
    printf("eb_v_gpu: %f, eb_v: %f\n", eb_v_gpu[maxdiff_index], eb_v[maxdiff_index]);

    int count_zero = 0;
    for (int i = 0; i < r1 * r2; ++i) {
        if(eb_u_gpu[i] == 0) count_zero++;
    }
    printf("count_zero in the data: %d\n", count_zero);
    printf("\n");

    free(eb);
    free(eb_u);
    free(eb_v);
    free(eb_u_gpu);
    free(eb_v_gpu);
    free(h_eq_U);
    free(h_eq_V);
}

template<typename T, typename Eq2>
void verify_tile_error_bounds(
        const Eq2* eq_dEb_U, const Eq2* eq_dEb_V,
        const Eq2* tile_eq_dEb_U, const Eq2* tile_eq_dEb_V,
        size_t r1, size_t r2, T max_pwr_eb, T threshold) {
    printf("TEST_RIGHTNESS\n");
    size_t num_elements = r1 * r2;
    Eq2 *h_eq_dEb_U = (Eq2 *) malloc(num_elements * sizeof(Eq2));
    Eq2 *h_eq_dEb_V = (Eq2 *) malloc(num_elements * sizeof(Eq2));
    cudaMemcpy(h_eq_dEb_U, eq_dEb_U, r1 * r2 * sizeof(Eq2), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_eq_dEb_V, eq_dEb_V, r1 * r2 * sizeof(Eq2), cudaMemcpyDeviceToHost);
    size_t tile_cols = (r2 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    size_t tile_rows = (r1 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    size_t tile_count = tile_cols * tile_rows;
    Eq2 *h_tile_U = (Eq2 *) malloc(tile_count * sizeof(Eq2));
    Eq2 *h_tile_V = (Eq2 *) malloc(tile_count * sizeof(Eq2));
    cudaMemcpy(h_tile_U, tile_eq_dEb_U, tile_count * sizeof(Eq2), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tile_V, tile_eq_dEb_V, tile_count * sizeof(Eq2), cudaMemcpyDeviceToHost);
    uint i = log2(max_pwr_eb / threshold)/2.0;
    printf("max_pwr_eb: %f, threshold: %f, i: %d\n", max_pwr_eb, threshold, i);
    size_t errors_U = 0, errors_V = 0;
    for (size_t ty = 0; ty < tile_rows; ty++) {
        for (size_t tx = 0; tx < tile_cols; tx++) {
            Eq2 min_U = std::numeric_limits<Eq2>::max();
            Eq2 min_V = std::numeric_limits<Eq2>::max();
            size_t y_end = std::min(r1, (ty + 1) * (size_t)LORENZO_TILE_DIM);
            size_t x_end = std::min(r2, (tx + 1) * (size_t)LORENZO_TILE_DIM);
            for (size_t y = ty * LORENZO_TILE_DIM; y < y_end; y++) {
                for (size_t x = tx * LORENZO_TILE_DIM; x < x_end; x++) {
                    size_t p = y * r2 + x;
                    min_U = std::min(min_U, h_eq_dEb_U[p]);
                    min_V = std::min(min_V, h_eq_dEb_V[p]);
                }
            }
            size_t tile_id = ty * tile_cols + tx;
            errors_U += h_tile_U[tile_id] != min_U;
            errors_V += h_tile_V[tile_id] != min_V;
        }
    }
    printf("tile EB U mismatches: %zu, V mismatches: %zu\n", errors_U, errors_V);
    free(h_eq_dEb_U);
    free(h_eq_dEb_V);
    free(h_tile_U);
    free(h_tile_V);
    printf("\n");
}

// compression with pre-computed error bounds
template<typename T, typename Eq1 = uint16_t, typename Eq2 = uint16_t>
unsigned char *
sz_compress_cp_preserve_2d_offline_gpu_legacy(const T * U, const T * V,
        Eq1 * eq_U, Eq1 * eq_V, Eq2 * eq_dEb,
        size_t r1, size_t r2, T max_pwr_eb,
        T* ot_val_U, uint32_t* ot_idx_U, uint32_t* ot_num_U, uint32_t* h_ot_num_U,
        T* ot_val_V, uint32_t* ot_idx_V, uint32_t* ot_num_V, uint32_t* h_ot_num_V,
        CucpszCodec codec,
        const char* out_fname = nullptr,
        const CpCompressDebugOptions& debug_options = CpCompressDebugOptions{},
        double* out_file_write_seconds = nullptr){
        

    size_t num_elements = r1 * r2;
    T *dU = nullptr, *dV = nullptr;
    T *row_dEb_U = nullptr, *row_dEb_V = nullptr;
    const T threshold = (T)(1.0 / (1 << 20));
    cudaStream_t stream;
    dim3 blockSize_v2(BLOCKSIZE_X, BLOCKSIZE_Y, 1);
    dim3 gridSize_v2((r2 + (blockSize_v2.x-2) - 1) / (blockSize_v2.x-2), 
        (r1 + (blockSize_v2.y-2)-1) / (blockSize_v2.y-2));
    dim3 blockSize_v3(BLOCKSIZE_X, BLOCKSIZE_Y, 1);
    dim3 gridSize_v3((r2 + (blockSize_v3.x-2) - 1) / (blockSize_v3.x-2), 
        (r1 + (blockSize_v3.y*NUM_PRE_THREAD-2)-1) / (blockSize_v3.y*NUM_PRE_THREAD-2));
    auto bytes = r1 * r2 * sizeof(T) * 2.0;
    auto GiB = 1024 * 1024 * 1024.0;
    thrust::counting_iterator<size_t> idx_first(0);
    thrust::counting_iterator<size_t> idx_last = idx_first + num_elements;
    T *ebIsZero_U_data = nullptr, *ebisZero_V_data = nullptr;
    uint32_t *zeroeb_U_word_offsets = nullptr, *zeroeb_V_word_offsets = nullptr;
    uint32_t *d_zeroeb_mask_U = nullptr, *d_zeroeb_mask_V = nullptr;
    int zero_eb_U_count = 0, zero_eb_V_count = 0;
    float ms_derive_eb = 0.0f, ms_row_eb = 0.0f, ms_lrz = 0.0f;
    float ms_special_classify = 0.0f, ms_word_scan = 0.0f, ms_zero_compact = 0.0f;
    cudaEvent_t _ce0 = nullptr, _ce1 = nullptr;
    cudaEventCreate(&_ce0); cudaEventCreate(&_ce1);
    size_t hf_lens[4] = {0, 0, 0, 0};
    float hf_encode_ms[4] = {0, 0, 0, 0};
    float hf_decode_ms[4] = {0, 0, 0, 0};
    float hf_wall_ms = 0.0f;
    float hf_kernel_ms = 0.0f;
    float hf_e2e_ms = 0.0f;
    float ans_kernel_ms = 0.0f;
    float ans_e2e_ms = 0.0f;
    uint8_t* hf_blobs[4] = {nullptr, nullptr, nullptr, nullptr};

    Eq2* eq_dEb_V = nullptr;
    Eq2* tile_eq_dEb_U = nullptr;
    Eq2* tile_eq_dEb_V = nullptr;
    size_t tile_cols = (r2 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    size_t tile_rows = (r1 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    size_t tile_count = tile_cols * tile_rows;
    uint8_t* d_land_bitpack = nullptr;
    size_t land_bitpack_bytes = 0;
    size_t land_bitpack_capacity = (num_elements + 7) / 8;
    size_t zeroeb_mask_bytes = bitmask_word_bytes(num_elements);
    size_t mask_word_count = (num_elements + 31) / 32;
    size_t land_count = 0;

    cudaMalloc(&dU, r1 * r2 * sizeof(T));
    cudaMalloc(&dV, r1 * r2 * sizeof(T));
    cudaMalloc(&eq_dEb_V, r1 * r2 * sizeof(Eq2));
    if (debug_options.use_tile_uniform_eb) {
        cudaMalloc(&tile_eq_dEb_U, tile_count * sizeof(Eq2));
        cudaMalloc(&tile_eq_dEb_V, tile_count * sizeof(Eq2));
    }
    cudaMalloc(&zeroeb_U_word_offsets, mask_word_count * sizeof(uint32_t));
    cudaMalloc(&zeroeb_V_word_offsets, mask_word_count * sizeof(uint32_t));
    cudaMalloc(&d_zeroeb_mask_U, zeroeb_mask_bytes);
    cudaMalloc(&d_zeroeb_mask_V, zeroeb_mask_bytes);
    cudaMalloc(&d_land_bitpack, zeroeb_mask_bytes);
    uint32_t *d_zeb_U_cnt = nullptr, *d_zeb_V_cnt = nullptr, *d_land_cnt = nullptr;
    cudaMalloc(&d_zeb_U_cnt, sizeof(uint32_t));
    cudaMalloc(&d_zeb_V_cnt, sizeof(uint32_t));
    cudaMalloc(&d_land_cnt, sizeof(uint32_t));

    auto release_compression_workspace = [&]() {
        if (dU) { cudaFree(dU); dU = nullptr; }
        if (dV) { cudaFree(dV); dV = nullptr; }
        if (row_dEb_U) { cudaFree(row_dEb_U); row_dEb_U = nullptr; }
        if (row_dEb_V) { cudaFree(row_dEb_V); row_dEb_V = nullptr; }
        if (tile_eq_dEb_U) { cudaFree(tile_eq_dEb_U); tile_eq_dEb_U = nullptr; }
        if (tile_eq_dEb_V) { cudaFree(tile_eq_dEb_V); tile_eq_dEb_V = nullptr; }
        if (eq_dEb_V) { cudaFree(eq_dEb_V); eq_dEb_V = nullptr; }
        if (d_land_bitpack) { cudaFree(d_land_bitpack); d_land_bitpack = nullptr; }
        if (ebIsZero_U_data) { cudaFree(ebIsZero_U_data); ebIsZero_U_data = nullptr; }
        if (zeroeb_U_word_offsets) { cudaFree(zeroeb_U_word_offsets); zeroeb_U_word_offsets = nullptr; }
        if (ebisZero_V_data) { cudaFree(ebisZero_V_data); ebisZero_V_data = nullptr; }
        if (zeroeb_V_word_offsets) { cudaFree(zeroeb_V_word_offsets); zeroeb_V_word_offsets = nullptr; }
        if (d_zeroeb_mask_U) { cudaFree(d_zeroeb_mask_U); d_zeroeb_mask_U = nullptr; }
        if (d_zeroeb_mask_V) { cudaFree(d_zeroeb_mask_V); d_zeroeb_mask_V = nullptr; }
        if (d_zeb_U_cnt) { cudaFree(d_zeb_U_cnt); d_zeb_U_cnt = nullptr; }
        if (d_zeb_V_cnt) { cudaFree(d_zeb_V_cnt); d_zeb_V_cnt = nullptr; }
        if (d_land_cnt) { cudaFree(d_land_cnt); d_land_cnt = nullptr; }
        if (_ce0) { cudaEventDestroy(_ce0); _ce0 = nullptr; }
        if (_ce1) { cudaEventDestroy(_ce1); _ce1 = nullptr; }
    };

    cudaMemcpy(dU, U, r1 * r2 * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, r1 * r2 * sizeof(T), cudaMemcpyHostToDevice);

    //RUN_DERIVE_EB
    if(debug_options.run_derive_eb){
        printf("\nRUN_DERIVE_EB\n");
        printf("gridSize_v2: %d, %d\n", gridSize_v2.x, gridSize_v2.y);
        cudaEventRecord(_ce0);
        derive_eb_offline_v2<<<gridSize_v2, blockSize_v2>>>(
            dU, dV, eq_dEb, eq_dEb_V, r1, r2, max_pwr_eb);
        cudaEventRecord(_ce1);
        cudaEventSynchronize(_ce1);
        cudaEventElapsedTime(&ms_derive_eb, _ce0, _ce1);
        printf("compute V3 eb_gpu done\n");
        printf("\n");
        
        if(debug_options.verify_derive_eb){
            verify_derive_eb_cpu_vs_gpu(
                U, V, eq_dEb, eq_dEb_V, r1, r2, max_pwr_eb, threshold);
        }

        printf("FUSED_LAND_EBZERO_TILE (tile=%dx%d)\n",
               LORENZO_TILE_DIM, LORENZO_TILE_DIM);
        const int replace_id = (int)(log2(max_pwr_eb / threshold) / 2.0);
        cudaMemset(d_zeroeb_mask_U, 0, zeroeb_mask_bytes);
        cudaMemset(d_zeroeb_mask_V, 0, zeroeb_mask_bytes);
        cudaMemset(d_land_bitpack, 0, zeroeb_mask_bytes);
        cudaMemset(d_zeb_U_cnt, 0, sizeof(uint32_t));
        cudaMemset(d_zeb_V_cnt, 0, sizeof(uint32_t));
        cudaMemset(d_land_cnt, 0, sizeof(uint32_t));

        dim3 special_block(32, 8, 1);
        dim3 special_grid((unsigned int)tile_cols, (unsigned int)tile_rows, 1);
        cudaEventRecord(_ce0);
        kernel_classify_specials_and_tile_eb<T, Eq2><<<special_grid, special_block>>>(
            dU, dV, eq_dEb, eq_dEb_V,
            d_zeroeb_mask_U, d_zeroeb_mask_V,
            reinterpret_cast<uint32_t*>(d_land_bitpack),
            debug_options.use_tile_uniform_eb ? tile_eq_dEb_U : nullptr,
            debug_options.use_tile_uniform_eb ? tile_eq_dEb_V : nullptr,
            (Eq2)replace_id, r1, r2, mask_word_count,
            debug_options.deal_with_land_data,
            debug_options.deal_with_ebzero);
        cudaEventRecord(_ce1);
        cudaEventSynchronize(_ce1);
        cudaEventElapsedTime(&ms_special_classify, _ce0, _ce1);

        constexpr int WORD_COUNT_BLOCK = 256;
        const int word_count_grid =
            (int)((mask_word_count + WORD_COUNT_BLOCK - 1) / WORD_COUNT_BLOCK);
        cudaEventRecord(_ce0);
        kernel_mask_word_counts_pair_and_land<<<word_count_grid, WORD_COUNT_BLOCK>>>(
            d_zeroeb_mask_U, d_zeroeb_mask_V,
            reinterpret_cast<const uint32_t*>(d_land_bitpack),
            zeroeb_U_word_offsets, zeroeb_V_word_offsets,
            d_land_cnt, mask_word_count);
        if (debug_options.deal_with_ebzero) {
            thrust::exclusive_scan(thrust::device,
                zeroeb_U_word_offsets,
                zeroeb_U_word_offsets + mask_word_count,
                zeroeb_U_word_offsets);
            thrust::exclusive_scan(thrust::device,
                zeroeb_V_word_offsets,
                zeroeb_V_word_offsets + mask_word_count,
                zeroeb_V_word_offsets);
            kernel_finalize_zeroeb_counts<<<1, 1>>>(
                d_zeroeb_mask_U, d_zeroeb_mask_V,
                zeroeb_U_word_offsets, zeroeb_V_word_offsets,
                d_zeb_U_cnt, d_zeb_V_cnt, mask_word_count);
        }
        cudaEventRecord(_ce1);
        cudaEventSynchronize(_ce1);
        cudaEventElapsedTime(&ms_word_scan, _ce0, _ce1);

        uint32_t land_count_u32 = 0;
        cudaMemcpy(&land_count_u32, d_land_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        land_count = land_count_u32;
        land_bitpack_bytes = land_count ? land_bitpack_capacity : 0;

        if (debug_options.deal_with_ebzero) {
            cudaMemcpy(&zero_eb_U_count, d_zeb_U_cnt,
                       sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zero_eb_V_count, d_zeb_V_cnt,
                       sizeof(uint32_t), cudaMemcpyDeviceToHost);

            //可以给一个足够大的空间，从而在初始化的时候分配，减少E2E时间
            if (zero_eb_U_count) {
                cudaMalloc(&ebIsZero_U_data, (size_t)zero_eb_U_count * sizeof(T));
            }
            if (zero_eb_V_count) {
                cudaMalloc(&ebisZero_V_data, (size_t)zero_eb_V_count * sizeof(T));
            }

            if (zero_eb_U_count || zero_eb_V_count) {
                constexpr int COMPACT_BLOCK = 256;
                constexpr int WARPS_PER_COMPACT_BLOCK = COMPACT_BLOCK / 32;
                const int compact_grid = (int)(
                    (mask_word_count + WARPS_PER_COMPACT_BLOCK - 1) /
                    WARPS_PER_COMPACT_BLOCK);
                cudaEventRecord(_ce0);
                kernel_compact_zeroeb_values_pair_by_word<T>
                    <<<compact_grid, COMPACT_BLOCK>>>(
                        dU, dV, d_zeroeb_mask_U, d_zeroeb_mask_V,
                        zeroeb_U_word_offsets, zeroeb_V_word_offsets,
                        ebIsZero_U_data, ebisZero_V_data,
                        num_elements, mask_word_count);
                cudaEventRecord(_ce1);
                cudaEventSynchronize(_ce1);
                cudaEventElapsedTime(&ms_zero_compact, _ce0, _ce1);
            }
        }

        printf("land_count: %zu  land_bitpack_bytes: %zu\n",
               land_count, land_bitpack_bytes);
        printf("zero_eb_U_count: %d\n", zero_eb_U_count);
        printf("zero_eb_V_count: %d\n", zero_eb_V_count);
        printf("  special classify: %.3f ms\n", ms_special_classify);
        printf("  bitmask word scan: %.3f ms\n", ms_word_scan);
        printf("  ordered zero pack: %.3f ms\n\n", ms_zero_compact);

        if(debug_options.use_tile_uniform_eb){
            printf("TILE_UNIFORM_EB: fused into classification\n\n");
        }
        else {
            cudaMalloc(&row_dEb_U, num_elements * sizeof(T));
            cudaMalloc(&row_dEb_V, num_elements * sizeof(T));
            cudaEventRecord(_ce0);
            thrust::for_each(thrust::device, idx_first, idx_last, [=] __device__ (size_t i) {
                row_dEb_U[i] = (eq_dEb[i] == 0) ? (T)0
                    : (T)(1ULL << (2 * eq_dEb[i])) * threshold;
                row_dEb_V[i] = (eq_dEb_V[i] == 0) ? (T)0
                    : (T)(1ULL << (2 * eq_dEb_V[i])) * threshold;
            });
            cudaEventRecord(_ce1);
            cudaEventSynchronize(_ce1);
            cudaEventElapsedTime(&ms_row_eb, _ce0, _ce1);
        }

        if(debug_options.run_quantization_lorenzo){
            printf("RUN_QUANTIZATION_LORENZO\n");
            cudaMemset(ot_num_U, 0, sizeof(uint32_t));
            cudaMemset(ot_num_V, 0, sizeof(uint32_t));
            *h_ot_num_U = 0, *h_ot_num_V=0;
            cudaMemset(eq_U, 0, r2 * r1 * sizeof(Eq1));
            cudaMemset(eq_V, 0, r2 * r1 * sizeof(Eq1));

            float lrz_U_ms = 0.0f, lrz_V_ms = 0.0f;
            if (debug_options.use_tile_uniform_eb) {
                // Parallel prefix-sum tile Lorenzo (uniform eb per tile).
                // Outliers stored as delta-codes (candidate=delta+radius), pre-scatter convention.
                psz::cuhip::GPU_PROTO_c_lorenzo_nd_with_outlier__bypass_outlier_struct__tile_eb<T, Eq1, Eq2>(
                    dU, dim3(r2, r1, 1), eq_U, ot_val_U, ot_idx_U, ot_num_U,
                    tile_eq_dEb_U, threshold, RADIUS, &lrz_U_ms, 0);
                psz::cuhip::GPU_PROTO_c_lorenzo_nd_with_outlier__bypass_outlier_struct__tile_eb<T, Eq1, Eq2>(
                    dV, dim3(r2, r1, 1), eq_V, ot_val_V, ot_idx_V, ot_num_V,
                    tile_eq_dEb_V, threshold, RADIUS, &lrz_V_ms, 0);
            } else {
                // Sequential row1d Lorenzo (exact-value outliers, post-scatter convention).
                psz::cuhip::GPU_PROTO_c_lorenzo_row1d__eb_list<T, Eq1>(
                    dU, dim3(r2, r1, 1), eq_U, ot_val_U, ot_idx_U, ot_num_U,
                    row_dEb_U, RADIUS, &lrz_U_ms, 0);
                psz::cuhip::GPU_PROTO_c_lorenzo_row1d__eb_list<T, Eq1>(
                    dV, dim3(r2, r1, 1), eq_V, ot_val_V, ot_idx_V, ot_num_V,
                    row_dEb_V, RADIUS, &lrz_V_ms, 0);
            }
            ms_lrz = lrz_U_ms + lrz_V_ms;
            cudaDeviceSynchronize();  // ensure ot_num arrays are ready for memcpy
            cudaMemcpy(h_ot_num_U, ot_num_U, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ot_num_V, ot_num_V, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            printf("ot_num_U: %d, ot_num_V: %d\n", *h_ot_num_U, *h_ot_num_V);
            if(debug_options.run_hf){
                size_t raw_eq  = num_elements * sizeof(Eq1);
                size_t raw_deb = num_elements * sizeof(Eq2);
                const bool use_ans = codec == CucpszCodec::Ans;
                const char* codec_label = use_ans ? "ANS" : "HF";
                printf("RUN_%s\n", codec_label);
                printf("  before %s: eq_U=%zu  eq_V=%zu  eq_dEb=%zu bytes\n",
                       codec_label,
                       raw_eq, raw_eq, raw_deb);
                cudaStreamCreate(&stream);
                if (debug_options.use_tile_uniform_eb && sizeof(Eq1) == sizeof(uint16_t)) {
                    if (use_ans) {
                        auto ans_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_ans_u2_arrays_timed(
                            reinterpret_cast<uint16_t*>(eq_U),
                            reinterpret_cast<uint16_t*>(eq_V),
                            num_elements, stream, hf_lens, hf_blobs,
                            &ans_kernel_ms);
                        ans_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - ans_e2e_start).count();
                    }
                    else {
                        size_t eq_hf_lens[2] = {0, 0};
                        float eq_hf_encode_ms[2] = {0.0f, 0.0f};
                        float eq_hf_decode_ms[2] = {0.0f, 0.0f};
                        uint8_t* eq_hf_blobs[2] = {nullptr, nullptr};
                        auto hf_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_huffman_u2_arrays_timed(
                            reinterpret_cast<uint16_t*>(eq_U), reinterpret_cast<uint16_t*>(eq_V),
                            num_elements, stream,
                            eq_hf_lens, eq_hf_encode_ms, eq_hf_decode_ms,
                            eq_hf_blobs, &hf_wall_ms, &hf_kernel_ms);
                        hf_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - hf_e2e_start).count();
                        hf_lens[0] = eq_hf_lens[0];
                        hf_lens[1] = eq_hf_lens[1];
                        hf_encode_ms[0] = eq_hf_encode_ms[0];
                        hf_encode_ms[1] = eq_hf_encode_ms[1];
                        hf_decode_ms[0] = eq_hf_decode_ms[0];
                        hf_decode_ms[1] = eq_hf_decode_ms[1];
                        hf_blobs[0] = eq_hf_blobs[0];
                        hf_blobs[1] = eq_hf_blobs[1];
                    }

                    copy_tile_eb_payloads<Eq2>(
                        tile_eq_dEb_U, tile_eq_dEb_V, tile_count,
                        hf_blobs[2], hf_blobs[3],
                        hf_lens[2], hf_lens[3]);

                    printf("  after  %s/pack: eq_U=%zu (%.1f%%)  eq_V=%zu (%.1f%%)  tile_dEb_U=%zu  tile_dEb_V=%zu\n",
                           codec_label,
                           hf_lens[0], hf_lens[0]*100.0/raw_eq,
                           hf_lens[1], hf_lens[1]*100.0/raw_eq,
                           hf_lens[2], hf_lens[3]);
                    printf("  tile EB payload: %zu tiles/field\n",
                           hf_lens[2] / sizeof(Eq2));
                }
                else if (sizeof(Eq1) == sizeof(uint16_t) && sizeof(Eq2) == sizeof(uint8_t)) {
                    if (use_ans) {
                        float ans_eq_ms = 0.0f, ans_eb_ms = 0.0f;
                        auto ans_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_ans_u2_arrays_timed(
                            reinterpret_cast<uint16_t*>(eq_U),
                            reinterpret_cast<uint16_t*>(eq_V),
                            num_elements, stream, hf_lens, hf_blobs, &ans_eq_ms);
                        run_gpu_ans_u1_arrays_timed(
                            reinterpret_cast<uint8_t*>(eq_dEb),
                            reinterpret_cast<uint8_t*>(eq_dEb_V),
                            num_elements, stream, hf_lens + 2, hf_blobs + 2, &ans_eb_ms);
                        ans_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - ans_e2e_start).count();
                        ans_kernel_ms = ans_eq_ms + ans_eb_ms;
                    }
                    else {
                        auto hf_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_huffman_u2_u1_arrays(
                            reinterpret_cast<uint16_t*>(eq_U), reinterpret_cast<uint16_t*>(eq_V),
                            reinterpret_cast<uint8_t*>(eq_dEb), reinterpret_cast<uint8_t*>(eq_dEb_V),
                            num_elements, stream,
                            hf_lens, hf_encode_ms, hf_decode_ms,
                            hf_blobs);
                        hf_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - hf_e2e_start).count();
                        hf_wall_ms = hf_encode_ms[0] + hf_encode_ms[1] +
                                     hf_encode_ms[2] + hf_encode_ms[3];
                        hf_kernel_ms = hf_wall_ms;
                    }
                    printf("  after  %s: eq_U=%zu (%.1f%%)  eq_V=%zu (%.1f%%)  eq_dEb_U=%zu (%.1f%%)  eq_dEb_V=%zu (%.1f%%)\n",
                           codec_label,
                           hf_lens[0], hf_lens[0]*100.0/raw_eq,
                           hf_lens[1], hf_lens[1]*100.0/raw_eq,
                           hf_lens[2], hf_lens[2]*100.0/raw_deb,
                           hf_lens[3], hf_lens[3]*100.0/raw_deb);
                }
                else if (sizeof(Eq1) == sizeof(uint8_t) && sizeof(Eq2) == sizeof(uint8_t)) {
                    if (use_ans) {
                        float ans_eq_ms = 0.0f, ans_eb_ms = 0.0f;
                        auto ans_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_ans_u1_arrays_timed(
                            reinterpret_cast<uint8_t*>(eq_U), reinterpret_cast<uint8_t*>(eq_V),
                            num_elements, stream, hf_lens, hf_blobs, &ans_eq_ms);
                        run_gpu_ans_u1_arrays_timed(
                            reinterpret_cast<uint8_t*>(eq_dEb), reinterpret_cast<uint8_t*>(eq_dEb_V),
                            num_elements, stream, hf_lens + 2, hf_blobs + 2, &ans_eb_ms);
                        ans_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - ans_e2e_start).count();
                        ans_kernel_ms = ans_eq_ms + ans_eb_ms;
                    }
                    else {
                        auto hf_e2e_start = std::chrono::steady_clock::now();
                        run_gpu_huffman_u1_arrays(
                            reinterpret_cast<uint8_t*>(eq_U), reinterpret_cast<uint8_t*>(eq_V),
                            reinterpret_cast<uint8_t*>(eq_dEb), reinterpret_cast<uint8_t*>(eq_dEb_V),
                            num_elements, stream,
                            hf_lens, hf_encode_ms, hf_decode_ms,
                            hf_blobs);
                        hf_e2e_ms = std::chrono::duration<float, std::milli>(
                            std::chrono::steady_clock::now() - hf_e2e_start).count();
                        hf_wall_ms = hf_encode_ms[0] + hf_encode_ms[1] +
                                     hf_encode_ms[2] + hf_encode_ms[3];
                        hf_kernel_ms = hf_wall_ms;
                    }
                    printf("  after  %s: eq_U=%zu (%.1f%%)  eq_V=%zu (%.1f%%)  eq_dEb_U=%zu (%.1f%%)  eq_dEb_V=%zu (%.1f%%)\n",
                           codec_label,
                           hf_lens[0], hf_lens[0]*100.0/raw_eq,
                           hf_lens[1], hf_lens[1]*100.0/raw_eq,
                           hf_lens[2], hf_lens[2]*100.0/raw_deb,
                           hf_lens[3], hf_lens[3]*100.0/raw_deb);
                }
                else {
                    printf("RUN_%s: unsupported Eq type combination.\n\n", codec_label);
                }
                cudaStreamDestroy(stream);

                {
                    const float codec_kernel_ms = use_ans ? ans_kernel_ms : hf_kernel_ms;
                    float total_ms = ms_derive_eb + ms_special_classify +
                                     ms_word_scan + ms_zero_compact +
                                     ms_row_eb + ms_lrz + codec_kernel_ms;
                    printf("COMPRESS_TIME (GPU kernels only)\n");
                    printf("  derive_eb  : %8.3f ms  (derive per-point EB IDs)\n", ms_derive_eb);
                    printf("  special_cls: %8.3f ms  (land mask + zeroEB classify%s)\n",
                           ms_special_classify,
                           debug_options.use_tile_uniform_eb ? " + tile min" : "");
                    printf("  word_scan  : %8.3f ms  (mask popcount + U/V word scans)\n", ms_word_scan);
                    printf("  zero_pack  : %8.3f ms  (ordered U/V zeroEB compaction)\n", ms_zero_compact);
                    printf("  row_eb     : %8.3f ms  (non-tile fallback only)\n", ms_row_eb);
                    printf("  lorenzo    : %8.3f ms  (U/V quantization)\n", ms_lrz);
                    if (use_ans) {
                        printf("  ans        : %8.3f ms  (byte split + nvCOMP ANS kernels)\n",
                               ans_kernel_ms);
                        printf("  ans-E2E    : %8.3f ms  (GPU + setup + ANS copies; excluded from total)\n",
                               ans_e2e_ms);
                    }
                    else {
                        printf("  huffman    : %8.3f ms  (U/V histogram + encode kernels)\n", hf_kernel_ms);
                        printf("  huffman-E2E: %8.3f ms  (CPU + GPU + Huffman copies; excluded from total)\n",
                               hf_e2e_ms);
                    }
                    printf("  total      : %8.3f ms  (%.2f GiB/s)\n\n",
                           total_ms, bytes / GiB / (total_ms / 1000));
                }

                // Write compressed data: copy ot and zeroeb arrays from GPU to host, then write file
                if (out_fname && hf_blobs[0] && hf_blobs[1] && hf_blobs[2] && hf_blobs[3]) {
                    cudaMemcpy(h_ot_num_U, ot_num_U, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_ot_num_V, ot_num_V, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    uint32_t cnt_ot_U = *h_ot_num_U, cnt_ot_V = *h_ot_num_V;
                    uint32_t cnt_zeb_U = (uint32_t)zero_eb_U_count, cnt_zeb_V = (uint32_t)zero_eb_V_count;

                    printf("  special_count_U=%u  (outlier=%u + zeroeb=%u)\n",
                           cnt_ot_U + cnt_zeb_U, cnt_ot_U, cnt_zeb_U);
                    printf("  special_count_V=%u  (outlier=%u + zeroeb=%u)\n",
                           cnt_ot_V + cnt_zeb_V, cnt_ot_V, cnt_zeb_V);

	                    uint32_t* h_ot_idx_U  = new uint32_t[cnt_ot_U  ? cnt_ot_U  : 1];
	                    float*    h_ot_val_U  = new float   [cnt_ot_U  ? cnt_ot_U  : 1];
	                    uint8_t*  h_zeb_mask_U = new uint8_t[cnt_zeb_U ? zeroeb_mask_bytes : 1];
	                    float*    h_zeb_val_U = new float   [cnt_zeb_U ? cnt_zeb_U : 1];
	                    uint32_t* h_ot_idx_V  = new uint32_t[cnt_ot_V  ? cnt_ot_V  : 1];
	                    float*    h_ot_val_V  = new float   [cnt_ot_V  ? cnt_ot_V  : 1];
	                    uint8_t*  h_zeb_mask_V = new uint8_t[cnt_zeb_V ? zeroeb_mask_bytes : 1];
	                    float*    h_zeb_val_V = new float   [cnt_zeb_V ? cnt_zeb_V : 1];

                    if (cnt_ot_U) {
                        cudaMemcpy(h_ot_idx_U, ot_idx_U, cnt_ot_U * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_ot_val_U, ot_val_U, cnt_ot_U * sizeof(float),    cudaMemcpyDeviceToHost);
	                    }
	                    if (cnt_zeb_U) {
	                        cudaMemcpy(h_zeb_mask_U, d_zeroeb_mask_U, zeroeb_mask_bytes, cudaMemcpyDeviceToHost);
	                        cudaMemcpy(h_zeb_val_U, ebIsZero_U_data,    cnt_zeb_U * sizeof(float),    cudaMemcpyDeviceToHost);
	                    }
                    if (cnt_ot_V) {
                        cudaMemcpy(h_ot_idx_V, ot_idx_V, cnt_ot_V * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        cudaMemcpy(h_ot_val_V, ot_val_V, cnt_ot_V * sizeof(float),    cudaMemcpyDeviceToHost);
	                    }
	                    if (cnt_zeb_V) {
	                        cudaMemcpy(h_zeb_mask_V, d_zeroeb_mask_V, zeroeb_mask_bytes, cudaMemcpyDeviceToHost);
	                        cudaMemcpy(h_zeb_val_V, ebisZero_V_data,    cnt_zeb_V * sizeof(float),    cudaMemcpyDeviceToHost);
	                    }

                    uint8_t* h_land_bitpack = nullptr;
                    if (land_bitpack_bytes > 0) {
                        h_land_bitpack = new uint8_t[land_bitpack_bytes];
                        cudaMemcpy(h_land_bitpack, d_land_bitpack, land_bitpack_bytes, cudaMemcpyDeviceToHost);
                    }

                    double file_write_seconds = write_cucpsz(out_fname, r1, r2, max_pwr_eb,
                        hf_blobs, hf_lens,
	                        cnt_ot_U,  h_ot_idx_U,  h_ot_val_U,
	                        cnt_zeb_U, h_zeb_mask_U, h_zeb_val_U,
	                        cnt_ot_V,  h_ot_idx_V,  h_ot_val_V,
	                        cnt_zeb_V, h_zeb_mask_V, h_zeb_val_V,
                        h_land_bitpack, land_bitpack_bytes,
                        codec,
                        debug_options.use_tile_uniform_eb ? 1u : 0u,
                        debug_options.use_tile_uniform_eb ? (uint32_t)LORENZO_TILE_DIM : 0u);
                    if (out_file_write_seconds) {
                        *out_file_write_seconds = file_write_seconds;
                    }
                    delete[] h_land_bitpack;

	                    delete[] h_ot_idx_U; delete[] h_ot_val_U;
	                    delete[] h_zeb_mask_U; delete[] h_zeb_val_U;
	                    delete[] h_ot_idx_V; delete[] h_ot_val_V;
	                    delete[] h_zeb_mask_V; delete[] h_zeb_val_V;
                    for (int i = 0; i < 4; i++) { delete[] hf_blobs[i]; hf_blobs[i] = nullptr; }
                }
            }

            if(debug_options.compute_ratio){
                printf("COMPUTE_RATIO\n");
                size_t zeroeb_mask_bytes_U = zero_eb_U_count ? zeroeb_mask_bytes : 0;
                size_t zeroeb_mask_bytes_V = zero_eb_V_count ? zeroeb_mask_bytes : 0;
                size_t sp_U_bytes = (*h_ot_num_U) * (sizeof(uint32_t) + sizeof(float)) +
                                    zeroeb_mask_bytes_U + (uint32_t)zero_eb_U_count * sizeof(float);
                size_t sp_V_bytes = (*h_ot_num_V) * (sizeof(uint32_t) + sizeof(float)) +
                                    zeroeb_mask_bytes_V + (uint32_t)zero_eb_V_count * sizeof(float);
                size_t original = r1 * r2 * sizeof(T);
                size_t compressed_U = hf_lens[0] + hf_lens[2] + sp_U_bytes;
                size_t compressed_V = hf_lens[1] + hf_lens[3] + sp_V_bytes;
                size_t compressed_payload = compressed_U + compressed_V;
                size_t compressed_file = sizeof(CucpszHeader) + land_bitpack_bytes + compressed_payload;
                printf("  outlier_U=%u  zeroeb_U=%d  outlier_V=%u  zeroeb_V=%d\n",
                       *h_ot_num_U, zero_eb_U_count, *h_ot_num_V, zero_eb_V_count);
                printf("U compression ratio: %f\n", (double)original / compressed_U);
                printf("V compression ratio: %f\n", (double)original / compressed_V);
                printf("Overall compression ratio: %f\n", (double)(original * 2) / compressed_file);
                printf("  compressed payload=%zu  file_estimate=%zu  land=%zu  header=%zu\n",
                       compressed_payload, compressed_file, land_bitpack_bytes, sizeof(CucpszHeader));
                printf("\n");
            }

            if(debug_options.write_debug_data){
                printf("WRITE_debug_DATA\n");
                //write the eq_U eq_V
                // 1. 从 GPU 拷贝到 Host
                Eq1* h_eq_U = new Eq1[r2 * r1];
                Eq1* h_eq_V = new Eq1[r2 * r1];
                Eq2* h_eq_dEb = new Eq2[r2 * r1];
                cudaMemcpy(h_eq_U, eq_U, r2 * r1 * sizeof(Eq1), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_eq_V, eq_V, r2 * r1 * sizeof(Eq1), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_eq_dEb, eq_dEb, r2 * r1 * sizeof(Eq2), cudaMemcpyDeviceToHost);
                if(debug_options.max_data){
                    printf("MAX_DATA\n");
                    int max_eq_U = 0, max_eq_V = 0;
                    for(int i = 0; i < num_elements; i++){
                        if(h_eq_U[i] > max_eq_U){
                            max_eq_U = h_eq_U[i];
                        }
                        if(h_eq_V[i] > max_eq_V){
                            max_eq_V = h_eq_V[i];
                        }
                    }
                    int max_eq_dEb = 0;
                    for(int i = 0; i < num_elements; i++){
                        if(h_eq_dEb[i] > max_eq_dEb){
                            max_eq_dEb = h_eq_dEb[i];
                        }
                    }
                    printf("max_eq_U: %d, max_eq_V: %d\n", max_eq_U, max_eq_V);
                    printf("max_eq_dEb: %d\n", max_eq_dEb);
                }

                // 2. 写入 .dat 文件
                std::ofstream outU("eq_U.dat", std::ios::out | std::ios::binary);
                outU.write(reinterpret_cast<char*>(h_eq_U), r2 * r1 * sizeof(Eq1));
                outU.close();
                std::ofstream outEB("eq_dEb.dat", std::ios::out | std::ios::binary);
                outEB.write(reinterpret_cast<char*>(h_eq_dEb), r2 * r1 * sizeof(Eq2));
                outEB.close();
                std::ofstream outV("eq_V.dat", std::ios::out | std::ios::binary);
                outV.write(reinterpret_cast<char*>(h_eq_V), r2 * r1 * sizeof(Eq1));
                outV.close();
                // 3. 释放内存
                delete[] h_eq_U;
                delete[] h_eq_V;
                delete[] h_eq_dEb;
                printf("finished write data\n");
                printf("\n");
            }

            printf("\n");
        }
    }  

    for (int i = 0; i < 4; i++) {
        delete[] hf_blobs[i];
        hf_blobs[i] = nullptr;
    }
    release_compression_workspace();
    return nullptr;

}

static void cp_cuda_check(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct CpCompressionWorkspace2D {
    CucpszCodec codec = CucpszCodec::Huffman;
    size_t n = 0;
    size_t tile_count = 0;
    size_t mask_word_count = 0;
    size_t zeroeb_mask_bytes = 0;
    size_t land_bitpack_capacity = 0;

    float* dU = nullptr;
    float* dV = nullptr;
    uint8_t* eq_dEb_V = nullptr;
    uint8_t* tile_eq_dEb_U = nullptr;
    uint8_t* tile_eq_dEb_V = nullptr;
    uint32_t* zeroeb_U_word_offsets = nullptr;
    uint32_t* zeroeb_V_word_offsets = nullptr;
    uint32_t* zeroeb_mask_U = nullptr;
    uint32_t* zeroeb_mask_V = nullptr;
    uint32_t* land_mask = nullptr;
    float* zeroeb_val_U = nullptr;
    float* zeroeb_val_V = nullptr;
    uint32_t* zeroeb_count_U = nullptr;
    uint32_t* zeroeb_count_V = nullptr;
    uint32_t* land_count = nullptr;
    void* scan_temp = nullptr;
    size_t scan_temp_bytes = 0;

    // Distinct pairs per pre-codec stage (rather than one pair reused four
    // times) so all four can be recorded back-to-back without an
    // intermediate cudaEventSynchronize; their elapsed times are only read
    // once, after the codec stage has already forced the stream to drain.
    cudaEvent_t stage_start = nullptr;
    cudaEvent_t stage_stop = nullptr;
    cudaEvent_t stage2_start = nullptr;
    cudaEvent_t stage2_stop = nullptr;
    cudaEvent_t stage3_start = nullptr;
    cudaEvent_t stage3_stop = nullptr;
    cudaEvent_t stage4_start = nullptr;
    cudaEvent_t stage4_stop = nullptr;
    cudaEvent_t e2e_start = nullptr;
    cudaEvent_t e2e_stop = nullptr;
    GpuHuffmanU2Workspace* huffman = nullptr;
    GpuAnsU2Workspace* ans = nullptr;

    CucpszExtraCodec extra_codec = CucpszExtraCodec::None;
    GpuZstdEncodeWorkspace* zstd = nullptr;
    GpuLz4EncodeWorkspace* lz4 = nullptr;

    CpCompressionWorkspace2D(
        size_t r1, size_t r2, CucpszCodec selected_codec,
        CucpszExtraCodec selected_extra_codec = CucpszExtraCodec::None)
        : codec(selected_codec), extra_codec(selected_extra_codec)
    {
        if (r1 == 0 || r2 == 0 || r1 > SIZE_MAX / r2) {
            throw std::invalid_argument("Invalid compression workspace dimensions");
        }
        n = r1 * r2;
        const size_t tile_cols = (r2 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
        const size_t tile_rows = (r1 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
        tile_count = tile_cols * tile_rows;
        mask_word_count = (n + 31) / 32;
        zeroeb_mask_bytes = mask_word_count * sizeof(uint32_t);
        land_bitpack_capacity = (n + 7) / 8;
        if (mask_word_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("CUB scan item count exceeds INT_MAX");
        }

        try {
            cp_cuda_check(cudaMalloc(&dU, n * sizeof(float)), "allocate device U");
            cp_cuda_check(cudaMalloc(&dV, n * sizeof(float)), "allocate device V");
            cp_cuda_check(cudaMalloc(&eq_dEb_V, n * sizeof(uint8_t)), "allocate V EB IDs");
            cp_cuda_check(cudaMalloc(&tile_eq_dEb_U, tile_count * sizeof(uint8_t)),
                          "allocate U tile EB IDs");
            cp_cuda_check(cudaMalloc(&tile_eq_dEb_V, tile_count * sizeof(uint8_t)),
                          "allocate V tile EB IDs");
            cp_cuda_check(cudaMalloc(&zeroeb_U_word_offsets, mask_word_count * sizeof(uint32_t)),
                          "allocate U zeroEB offsets");
            cp_cuda_check(cudaMalloc(&zeroeb_V_word_offsets, mask_word_count * sizeof(uint32_t)),
                          "allocate V zeroEB offsets");
            cp_cuda_check(cudaMalloc(&zeroeb_mask_U, zeroeb_mask_bytes),
                          "allocate U zeroEB mask");
            cp_cuda_check(cudaMalloc(&zeroeb_mask_V, zeroeb_mask_bytes),
                          "allocate V zeroEB mask");
            cp_cuda_check(cudaMalloc(&land_mask, zeroeb_mask_bytes), "allocate land mask");

            // Full-capacity arrays remove the data-dependent cudaMalloc from compression.
            cp_cuda_check(cudaMalloc(&zeroeb_val_U, n * sizeof(float)),
                          "allocate U zeroEB values");
            cp_cuda_check(cudaMalloc(&zeroeb_val_V, n * sizeof(float)),
                          "allocate V zeroEB values");
            cp_cuda_check(cudaMalloc(&zeroeb_count_U, sizeof(uint32_t)),
                          "allocate U zeroEB count");
            cp_cuda_check(cudaMalloc(&zeroeb_count_V, sizeof(uint32_t)),
                          "allocate V zeroEB count");
            cp_cuda_check(cudaMalloc(&land_count, sizeof(uint32_t)), "allocate land count");

            cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                              nullptr, scan_temp_bytes,
                              zeroeb_U_word_offsets, zeroeb_U_word_offsets,
                              static_cast<int>(mask_word_count)),
                          "query CUB scan workspace");
            cp_cuda_check(cudaMalloc(&scan_temp, scan_temp_bytes), "allocate CUB scan workspace");
            cp_cuda_check(cudaEventCreate(&stage_start), "create stage start event");
            cp_cuda_check(cudaEventCreate(&stage_stop), "create stage stop event");
            cp_cuda_check(cudaEventCreate(&stage2_start), "create stage2 start event");
            cp_cuda_check(cudaEventCreate(&stage2_stop), "create stage2 stop event");
            cp_cuda_check(cudaEventCreate(&stage3_start), "create stage3 start event");
            cp_cuda_check(cudaEventCreate(&stage3_stop), "create stage3 stop event");
            cp_cuda_check(cudaEventCreate(&stage4_start), "create stage4 start event");
            cp_cuda_check(cudaEventCreate(&stage4_stop), "create stage4 stop event");
            cp_cuda_check(cudaEventCreate(&e2e_start), "create E2E start event");
            cp_cuda_check(cudaEventCreate(&e2e_stop), "create E2E stop event");
            const bool needs_packing = extra_codec != CucpszExtraCodec::None;
            if (codec == CucpszCodec::Huffman) {
                huffman = create_gpu_huffman_u2_workspace(n);
            }
            else {
                ans = create_gpu_ans_u2_workspace(n, nullptr, needs_packing);
            }
            if (needs_packing) {
                // Only the two entropy-coded quant U/V blobs go through
                // Zstd/LZ4 here -- tile_eq_dEb_U/V are raw (uncompressed)
                // bytes, not ans/hf output.
                const size_t max_u2 = cucpsz_lossless_worst_case_bound(n, sizeof(uint16_t));
                const size_t max_input_bytes[2] = {max_u2, max_u2};
                if (extra_codec == CucpszExtraCodec::Zstd) {
                    zstd = create_gpu_zstd_encode_workspace(max_input_bytes, 2, nullptr);
                }
                else {
                    lz4 = create_gpu_lz4_encode_workspace(max_input_bytes, 2, nullptr);
                }
            }
        }
        catch (...) {
            release();
            throw;
        }
    }

    CpCompressionWorkspace2D(const CpCompressionWorkspace2D&) = delete;
    CpCompressionWorkspace2D& operator=(const CpCompressionWorkspace2D&) = delete;

    ~CpCompressionWorkspace2D() { release(); }

private:
    void release()
    {
        if (zstd) destroy_gpu_zstd_encode_workspace(zstd);
        zstd = nullptr;
        if (lz4) destroy_gpu_lz4_encode_workspace(lz4);
        lz4 = nullptr;
        if (ans) destroy_gpu_ans_u2_workspace(ans);
        ans = nullptr;
        if (huffman) destroy_gpu_huffman_u2_workspace(huffman);
        huffman = nullptr;
        if (e2e_start) cudaEventDestroy(e2e_start);
        if (e2e_stop) cudaEventDestroy(e2e_stop);
        if (stage_start) cudaEventDestroy(stage_start);
        if (stage_stop) cudaEventDestroy(stage_stop);
        if (stage2_start) cudaEventDestroy(stage2_start);
        if (stage2_stop) cudaEventDestroy(stage2_stop);
        if (stage3_start) cudaEventDestroy(stage3_start);
        if (stage3_stop) cudaEventDestroy(stage3_stop);
        if (stage4_start) cudaEventDestroy(stage4_start);
        if (stage4_stop) cudaEventDestroy(stage4_stop);
        e2e_start = e2e_stop = stage_start = stage_stop = nullptr;
        stage2_start = stage2_stop = stage3_start = stage3_stop = nullptr;
        stage4_start = stage4_stop = nullptr;
        if (scan_temp) cudaFree(scan_temp);
        if (land_count) cudaFree(land_count);
        if (zeroeb_count_V) cudaFree(zeroeb_count_V);
        if (zeroeb_count_U) cudaFree(zeroeb_count_U);
        if (zeroeb_val_V) cudaFree(zeroeb_val_V);
        if (zeroeb_val_U) cudaFree(zeroeb_val_U);
        if (land_mask) cudaFree(land_mask);
        if (zeroeb_mask_V) cudaFree(zeroeb_mask_V);
        if (zeroeb_mask_U) cudaFree(zeroeb_mask_U);
        if (zeroeb_V_word_offsets) cudaFree(zeroeb_V_word_offsets);
        if (zeroeb_U_word_offsets) cudaFree(zeroeb_U_word_offsets);
        if (tile_eq_dEb_V) cudaFree(tile_eq_dEb_V);
        if (tile_eq_dEb_U) cudaFree(tile_eq_dEb_U);
        if (eq_dEb_V) cudaFree(eq_dEb_V);
        if (dV) cudaFree(dV);
        if (dU) cudaFree(dU);
        scan_temp = nullptr;
        land_count = zeroeb_count_V = zeroeb_count_U = nullptr;
        zeroeb_val_V = zeroeb_val_U = nullptr;
        land_mask = zeroeb_mask_V = zeroeb_mask_U = nullptr;
        zeroeb_V_word_offsets = zeroeb_U_word_offsets = nullptr;
        tile_eq_dEb_V = tile_eq_dEb_U = eq_dEb_V = nullptr;
        dV = dU = nullptr;
    }
};

struct CpCompressedDeviceResult2D {
    CucpszCodec codec = CucpszCodec::Huffman;
    size_t r1 = 0;
    size_t r2 = 0;
    float max_pwr_eb = 0.0f;
    uint8_t* blobs[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t blob_lens[4] = {0, 0, 0, 0};
    uint32_t* outlier_count_U = nullptr;
    uint32_t* outlier_count_V = nullptr;
    uint32_t* outlier_idx_U = nullptr;
    uint32_t* outlier_idx_V = nullptr;
    float* outlier_val_U = nullptr;
    float* outlier_val_V = nullptr;
    uint32_t* zeroeb_count_U = nullptr;
    uint32_t* zeroeb_count_V = nullptr;
    uint32_t* zeroeb_mask_U = nullptr;
    uint32_t* zeroeb_mask_V = nullptr;
    float* zeroeb_val_U = nullptr;
    float* zeroeb_val_V = nullptr;
    uint32_t* land_count = nullptr;
    uint32_t* land_mask = nullptr;
    size_t mask_bytes = 0;
    size_t land_bitpack_capacity = 0;
    GpuAnsU2Workspace* ans_workspace = nullptr;
    CucpszExtraCodec extra_codec = CucpszExtraCodec::None;
};

// GPU-resident codec path. All allocations and input H2D transfers are owned by
// the caller; on return every compressed segment still resides on the GPU.
// this version increase the E2E throughput, which defined in cuszp paper.
static void sz_compress_cp_preserve_2d_offline_gpu(
    const float* dU, const float* dV,
    uint16_t* eq_U, uint16_t* eq_V, uint8_t* eq_dEb_U,
    size_t r1, size_t r2, float max_pwr_eb,
    float* ot_val_U, uint32_t* ot_idx_U, uint32_t* ot_num_U,
    float* ot_val_V, uint32_t* ot_idx_V, uint32_t* ot_num_V,
    CpCompressionWorkspace2D& workspace,
    CpCompressedDeviceResult2D& result,
    CucpszCodec codec,
    const CpCompressDebugOptions& debug_options)
{
    const size_t n = r1 * r2;
    if (workspace.n != n) throw std::invalid_argument("Compression workspace size mismatch");
    if (!debug_options.run_derive_eb || !debug_options.run_quantization_lorenzo ||
        !debug_options.run_hf || !debug_options.use_tile_uniform_eb) {
        throw std::invalid_argument(
            "GPU-resident compression requires derive EB, tile Lorenzo, and entropy coding");
    }
    if (workspace.codec != codec) {
        throw std::invalid_argument("Compression workspace codec mismatch");
    }
    if (debug_options.verify_derive_eb || debug_options.write_debug_data) {
        throw std::invalid_argument(
            "Host debug downloads are disabled in the GPU-resident compression path");
    }

    const float threshold = 1.0f / (1 << 20);
    const size_t tile_cols = (r2 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    const size_t tile_rows = (r1 + LORENZO_TILE_DIM - 1) / LORENZO_TILE_DIM;
    dim3 derive_block(BLOCKSIZE_X, BLOCKSIZE_Y, 1);
    dim3 derive_grid(
        (r2 + derive_block.x - 3) / (derive_block.x - 2),
        (r1 + derive_block.y - 3) / (derive_block.y - 2));
    float ms_derive_eb = 0.0f;
    float ms_special_classify = 0.0f;
    float ms_word_scan = 0.0f;
    float ms_zero_compact = 0.0f;
    float ms_lrz = 0.0f;
    float hf_encode_ms[2] = {0.0f, 0.0f};
    float hf_wall_ms = 0.0f;
    float hf_kernel_ms = 0.0f;
    uint8_t* hf_device_blobs[2] = {nullptr, nullptr};
    size_t hf_lens[2] = {0, 0};
    float ans_kernel_ms = 0.0f;
    float ans_device_ms = 0.0f;

    printf("\nRUN_DERIVE_EB\n");
    printf("gridSize_v2: %u, %u\n", derive_grid.x, derive_grid.y);
    cudaEventRecord(workspace.stage_start);
    derive_eb_offline_v2<<<derive_grid, derive_block>>>(
        dU, dV, eq_dEb_U, workspace.eq_dEb_V, r1, r2, max_pwr_eb);
    cudaEventRecord(workspace.stage_stop);

    printf("FUSED_LAND_EBZERO_TILE (tile=%dx%d)\n",
           LORENZO_TILE_DIM, LORENZO_TILE_DIM);
    const int replace_id = static_cast<int>(log2(max_pwr_eb / threshold) / 2.0);
    cudaMemset(workspace.zeroeb_mask_U, 0, workspace.zeroeb_mask_bytes);
    cudaMemset(workspace.zeroeb_mask_V, 0, workspace.zeroeb_mask_bytes);
    cudaMemset(workspace.land_mask, 0, workspace.zeroeb_mask_bytes);
    cudaMemset(workspace.zeroeb_count_U, 0, sizeof(uint32_t));
    cudaMemset(workspace.zeroeb_count_V, 0, sizeof(uint32_t));
    cudaMemset(workspace.land_count, 0, sizeof(uint32_t));

    dim3 special_block(32, 8, 1);
    dim3 special_grid(
        static_cast<unsigned int>(tile_cols),
        static_cast<unsigned int>(tile_rows), 1);
    cudaEventRecord(workspace.stage2_start);
    kernel_classify_specials_and_tile_eb<float, uint8_t>
        <<<special_grid, special_block>>>(
            dU, dV, eq_dEb_U, workspace.eq_dEb_V,
            workspace.zeroeb_mask_U, workspace.zeroeb_mask_V,
            workspace.land_mask,
            workspace.tile_eq_dEb_U, workspace.tile_eq_dEb_V,
            static_cast<uint8_t>(replace_id), r1, r2,
            workspace.mask_word_count,
            debug_options.deal_with_land_data,
            debug_options.deal_with_ebzero);
    cudaEventRecord(workspace.stage2_stop);

    constexpr int word_block = 256;
    const int word_grid = static_cast<int>(
        (workspace.mask_word_count + word_block - 1) / word_block);
    cudaEventRecord(workspace.stage3_start);
    kernel_mask_word_counts_pair_and_land<<<word_grid, word_block>>>(
        workspace.zeroeb_mask_U, workspace.zeroeb_mask_V,
        workspace.land_mask,
        workspace.zeroeb_U_word_offsets, workspace.zeroeb_V_word_offsets,
        workspace.land_count, workspace.mask_word_count);
    cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                      workspace.scan_temp, workspace.scan_temp_bytes,
                      workspace.zeroeb_U_word_offsets,
                      workspace.zeroeb_U_word_offsets,
                      static_cast<int>(workspace.mask_word_count)),
                  "scan U zeroEB word counts");
    cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                      workspace.scan_temp, workspace.scan_temp_bytes,
                      workspace.zeroeb_V_word_offsets,
                      workspace.zeroeb_V_word_offsets,
                      static_cast<int>(workspace.mask_word_count)),
                  "scan V zeroEB word counts");
    kernel_finalize_zeroeb_counts<<<1, 1>>>(
        workspace.zeroeb_mask_U, workspace.zeroeb_mask_V,
        workspace.zeroeb_U_word_offsets, workspace.zeroeb_V_word_offsets,
        workspace.zeroeb_count_U, workspace.zeroeb_count_V,
        workspace.mask_word_count);
    cudaEventRecord(workspace.stage3_stop);

    constexpr int compact_block = 256;
    constexpr int compact_warps = compact_block / 32;
    const int compact_grid = static_cast<int>(
        (workspace.mask_word_count + compact_warps - 1) / compact_warps);
    cudaEventRecord(workspace.stage4_start);
    kernel_compact_zeroeb_values_pair_by_word<float>
        <<<compact_grid, compact_block>>>(
            dU, dV,
            workspace.zeroeb_mask_U, workspace.zeroeb_mask_V,
            workspace.zeroeb_U_word_offsets, workspace.zeroeb_V_word_offsets,
            workspace.zeroeb_val_U, workspace.zeroeb_val_V,
            n, workspace.mask_word_count);
    cudaEventRecord(workspace.stage4_stop);
    // Elapsed times for all four stages above are read after the Lorenzo and
    // codec stages below, which already force the stream to drain (Huffman's
    // encode_timed and ANS's compress() both block internally) — so no extra
    // cudaEventSynchronize is needed here to get accurate stage timings.

    printf("RUN_QUANTIZATION_LORENZO\n");
    cudaMemset(ot_num_U, 0, sizeof(uint32_t));
    cudaMemset(ot_num_V, 0, sizeof(uint32_t));
    cudaMemset(eq_U, 0, n * sizeof(uint16_t));
    cudaMemset(eq_V, 0, n * sizeof(uint16_t));
    float lrz_U_ms = 0.0f, lrz_V_ms = 0.0f;
    psz::cuhip::GPU_PROTO_c_lorenzo_nd_with_outlier__bypass_outlier_struct__tile_eb
        <float, uint16_t, uint8_t>(
            const_cast<float*>(dU), dim3(r2, r1, 1),
            eq_U, ot_val_U, ot_idx_U, ot_num_U,
            workspace.tile_eq_dEb_U, threshold, RADIUS, &lrz_U_ms, 0);
    psz::cuhip::GPU_PROTO_c_lorenzo_nd_with_outlier__bypass_outlier_struct__tile_eb
        <float, uint16_t, uint8_t>(
            const_cast<float*>(dV), dim3(r2, r1, 1),
            eq_V, ot_val_V, ot_idx_V, ot_num_V,
            workspace.tile_eq_dEb_V, threshold, RADIUS, &lrz_V_ms, 0);
    ms_lrz = lrz_U_ms + lrz_V_ms;

    if (codec == CucpszCodec::Huffman) {
        run_gpu_huffman_u2_arrays_device(
            workspace.huffman, eq_U, eq_V, n, nullptr,
            hf_lens, hf_device_blobs, hf_encode_ms,
            &hf_wall_ms, &hf_kernel_ms);
    }
    else {
        printf("RUN_ANS (device-resident output)\n");
        auto ans_start = std::chrono::steady_clock::now();
        run_gpu_ans_u2_arrays_device(
            workspace.ans, eq_U, eq_V, n, &ans_kernel_ms);
        ans_device_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - ans_start).count();
    }

    // Optional second-stage nvCOMP Zstd/LZ4 pass over the two entropy-coded
    // quant U/V blobs (tile_eq_dEb_U/V are raw bytes, never ans/hf-coded, so
    // they are never fed through this stage). Runs on the same "2 device
    // blobs" shape for both codecs and either extra compressor.
    float extra_kernel_ms = 0.0f;
    float extra_wall_ms = 0.0f;
    uint8_t* extra_device_blobs[2] = {nullptr, nullptr};
    size_t extra_lens[2] = {0, 0};
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        const auto extra_start = std::chrono::steady_clock::now();
        const uint8_t* codec_blobs[2];
        size_t codec_blob_lens[2];
        if (codec == CucpszCodec::Ans) {
            uint8_t* u2_blobs[2];
            size_t u2_lens[2];
            pack_gpu_ans_u2_device_blobs(workspace.ans, u2_blobs, u2_lens);
            codec_blobs[0] = u2_blobs[0]; codec_blobs[1] = u2_blobs[1];
            codec_blob_lens[0] = u2_lens[0]; codec_blob_lens[1] = u2_lens[1];
        }
        else {
            codec_blobs[0] = hf_device_blobs[0]; codec_blobs[1] = hf_device_blobs[1];
            codec_blob_lens[0] = hf_lens[0]; codec_blob_lens[1] = hf_lens[1];
        }
        if (workspace.extra_codec == CucpszExtraCodec::Zstd) {
            run_gpu_zstd_compress_device(
                workspace.zstd, codec_blobs, codec_blob_lens, 2,
                extra_device_blobs, extra_lens, &extra_kernel_ms);
        }
        else {
            run_gpu_lz4_compress_device(
                workspace.lz4, codec_blobs, codec_blob_lens, 2,
                extra_device_blobs, extra_lens, &extra_kernel_ms);
        }
        extra_wall_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - extra_start).count();
    }

    // Lorenzo and the codec call above both block internally, so the whole
    // stream — including the four pre-codec stages recorded earlier — is
    // guaranteed complete here; read all four stage timings in one place.
    cudaEventElapsedTime(&ms_derive_eb, workspace.stage_start, workspace.stage_stop);
    cudaEventElapsedTime(
        &ms_special_classify, workspace.stage2_start, workspace.stage2_stop);
    cudaEventElapsedTime(&ms_word_scan, workspace.stage3_start, workspace.stage3_stop);
    cudaEventElapsedTime(&ms_zero_compact, workspace.stage4_start, workspace.stage4_stop);

    result.codec = codec;
    result.r1 = r1;
    result.r2 = r2;
    result.max_pwr_eb = max_pwr_eb;
    result.extra_codec = workspace.extra_codec;
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        result.blobs[0] = extra_device_blobs[0];
        result.blobs[1] = extra_device_blobs[1];
        result.blob_lens[0] = extra_lens[0];
        result.blob_lens[1] = extra_lens[1];
    }
    else {
        result.blobs[0] = hf_device_blobs[0];
        result.blobs[1] = hf_device_blobs[1];
        result.blob_lens[0] = hf_lens[0];
        result.blob_lens[1] = hf_lens[1];
    }
    result.blobs[2] = workspace.tile_eq_dEb_U;
    result.blobs[3] = workspace.tile_eq_dEb_V;
    result.blob_lens[2] = workspace.tile_count * sizeof(uint8_t);
    result.blob_lens[3] = workspace.tile_count * sizeof(uint8_t);
    result.ans_workspace = workspace.ans;
    result.outlier_count_U = ot_num_U;
    result.outlier_count_V = ot_num_V;
    result.outlier_idx_U = ot_idx_U;
    result.outlier_idx_V = ot_idx_V;
    result.outlier_val_U = ot_val_U;
    result.outlier_val_V = ot_val_V;
    result.zeroeb_count_U = workspace.zeroeb_count_U;
    result.zeroeb_count_V = workspace.zeroeb_count_V;
    result.zeroeb_mask_U = workspace.zeroeb_mask_U;
    result.zeroeb_mask_V = workspace.zeroeb_mask_V;
    result.zeroeb_val_U = workspace.zeroeb_val_U;
    result.zeroeb_val_V = workspace.zeroeb_val_V;
    result.land_count = workspace.land_count;
    result.land_mask = workspace.land_mask;
    result.mask_bytes = workspace.zeroeb_mask_bytes;
    result.land_bitpack_capacity = workspace.land_bitpack_capacity;

    const double input_bytes = static_cast<double>(n) * 2.0 * sizeof(float);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const float codec_kernel_ms = codec == CucpszCodec::Huffman
        ? hf_kernel_ms : ans_kernel_ms;
    const float kernel_total = ms_derive_eb + ms_special_classify +
                               ms_word_scan + ms_zero_compact + ms_lrz +
                               codec_kernel_ms + extra_kernel_ms;
    const char* extra_name = cucpsz_extra_codec_name(workspace.extra_codec);
    printf("COMPRESS_TIME (GPU kernels only)\n");
    printf("  derive_eb  : %8.3f ms  (derive per-point EB IDs)\n", ms_derive_eb);
    printf("  special_cls: %8.3f ms  (land/zeroEB masks + tile minimum EB)\n",
           ms_special_classify);
    printf("  word_scan  : %8.3f ms  (mask popcount + CUB U/V prefix scans)\n",
           ms_word_scan);
    printf("  zero_pack  : %8.3f ms  (ordered U/V zeroEB compaction)\n",
           ms_zero_compact);
    printf("  lorenzo    : %8.3f ms  (U/V tile quantization)\n", ms_lrz);
    if (codec == CucpszCodec::Huffman) {
        printf("  huffman    : %8.3f ms  (U/V histogram + encode kernels)\n",
               hf_kernel_ms);
    }
    else {
        printf("  ans        : %8.3f ms  (byte split + nvCOMP ANS kernels)\n",
               ans_kernel_ms);
    }
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        printf("  %-11s: %8.3f ms  (nvCOMP %s over the two quant blobs)\n",
               extra_name, extra_kernel_ms, extra_name);
    }
    printf("  total      : %8.3f ms  (%.2f GiB/s)\n",
           kernel_total, input_bytes / gib / (kernel_total / 1000.0));
    if (codec == CucpszCodec::Huffman) {
        printf("  huffman-E2E: %8.3f ms  (CPU codebook + GPU + small metadata copies; excluded above)\n",
               hf_wall_ms);
    }
    else {
        printf("  ans-call   : %8.3f ms  (launch + GPU + sync; ans kernels already included in total)\n",
               ans_device_ms);
    }
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        const std::string extra_e2e_label = std::string(extra_name) + "-E2E";
        printf("  %-11s: %8.3f ms  (%s call wall; kernel already in total)\n",
               extra_e2e_label.c_str(), extra_wall_ms, extra_name);
    }
    printf("\n");
}

static double download_and_write_cucpsz(
    const char* fname,
    const CpCompressedDeviceResult2D& result,
    double* out_download_seconds)
{
    using Clock = std::chrono::steady_clock;
    auto download_start = Clock::now();
    uint32_t ot_count_U = 0, ot_count_V = 0;
    uint32_t zeroeb_count_U = 0, zeroeb_count_V = 0;
    uint32_t land_count = 0;
    cudaMemcpy(&ot_count_U, result.outlier_count_U, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&ot_count_V, result.outlier_count_V, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&zeroeb_count_U, result.zeroeb_count_U, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&zeroeb_count_V, result.zeroeb_count_V, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&land_count, result.land_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    uint8_t* h_blobs[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t h_blob_lens[4] = {
        result.blob_lens[0], result.blob_lens[1],
        result.blob_lens[2], result.blob_lens[3]};
    int first_direct_blob = 0;
    // ANS output normally needs its own header+low/high packing on download
    // -- unless Zstd/LZ4 already packed and compressed it, in which case
    // result.blobs[0]/[1] hold the final compressed bytes directly, same as
    // the Huffman path.
    if (result.codec == CucpszCodec::Ans && result.extra_codec == CucpszExtraCodec::None) {
        download_gpu_ans_u2_arrays(
            result.ans_workspace, h_blobs, h_blob_lens);
        first_direct_blob = 2;
    }
    for (int i = first_direct_blob; i < 4; ++i) {
        h_blobs[i] = new uint8_t[h_blob_lens[i] ? h_blob_lens[i] : 1];
        if (h_blob_lens[i]) {
            cudaMemcpy(h_blobs[i], result.blobs[i], h_blob_lens[i], cudaMemcpyDeviceToHost);
        }
    }

    uint32_t* h_ot_idx_U = new uint32_t[ot_count_U ? ot_count_U : 1];
    uint32_t* h_ot_idx_V = new uint32_t[ot_count_V ? ot_count_V : 1];
    float* h_ot_val_U = new float[ot_count_U ? ot_count_U : 1];
    float* h_ot_val_V = new float[ot_count_V ? ot_count_V : 1];
    uint8_t* h_zeroeb_mask_U = new uint8_t[zeroeb_count_U ? result.mask_bytes : 1];
    uint8_t* h_zeroeb_mask_V = new uint8_t[zeroeb_count_V ? result.mask_bytes : 1];
    float* h_zeroeb_val_U = new float[zeroeb_count_U ? zeroeb_count_U : 1];
    float* h_zeroeb_val_V = new float[zeroeb_count_V ? zeroeb_count_V : 1];
    if (ot_count_U) {
        cudaMemcpy(h_ot_idx_U, result.outlier_idx_U,
                   ot_count_U * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ot_val_U, result.outlier_val_U,
                   ot_count_U * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (ot_count_V) {
        cudaMemcpy(h_ot_idx_V, result.outlier_idx_V,
                   ot_count_V * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ot_val_V, result.outlier_val_V,
                   ot_count_V * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (zeroeb_count_U) {
        cudaMemcpy(h_zeroeb_mask_U, result.zeroeb_mask_U,
                   result.mask_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_zeroeb_val_U, result.zeroeb_val_U,
                   zeroeb_count_U * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (zeroeb_count_V) {
        cudaMemcpy(h_zeroeb_mask_V, result.zeroeb_mask_V,
                   result.mask_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_zeroeb_val_V, result.zeroeb_val_V,
                   zeroeb_count_V * sizeof(float), cudaMemcpyDeviceToHost);
    }
    const size_t land_bytes = land_count ? result.land_bitpack_capacity : 0;
    uint8_t* h_land = new uint8_t[land_bytes ? land_bytes : 1];
    if (land_bytes) {
        cudaMemcpy(h_land, result.land_mask, land_bytes, cudaMemcpyDeviceToHost);
    }
    const double download_seconds =
        std::chrono::duration<double>(Clock::now() - download_start).count();
    if (out_download_seconds) *out_download_seconds = download_seconds;

    printf("COMPRESSED_RESULT\n");
    printf("  outlier_U=%u  zeroeb_U=%u  outlier_V=%u  zeroeb_V=%u  land=%u\n",
           ot_count_U, zeroeb_count_U, ot_count_V, zeroeb_count_V, land_count);
    double write_seconds = write_cucpsz(
        fname, result.r1, result.r2, result.max_pwr_eb,
        h_blobs, h_blob_lens,
        ot_count_U, h_ot_idx_U, h_ot_val_U,
        zeroeb_count_U, h_zeroeb_mask_U, h_zeroeb_val_U,
        ot_count_V, h_ot_idx_V, h_ot_val_V,
        zeroeb_count_V, h_zeroeb_mask_V, h_zeroeb_val_V,
        h_land, land_bytes, result.codec,
        1u, static_cast<uint32_t>(LORENZO_TILE_DIM),
        cucpsz_flags_with_extra_codec(0u, result.extra_codec));

    const size_t original_field_bytes = result.r1 * result.r2 * sizeof(float);
    const size_t special_U = ot_count_U * (sizeof(uint32_t) + sizeof(float)) +
                             (zeroeb_count_U ? result.mask_bytes : 0) +
                             zeroeb_count_U * sizeof(float);
    const size_t special_V = ot_count_V * (sizeof(uint32_t) + sizeof(float)) +
                             (zeroeb_count_V ? result.mask_bytes : 0) +
                             zeroeb_count_V * sizeof(float);
    const size_t compressed_U = h_blob_lens[0] + h_blob_lens[2] + special_U;
    const size_t compressed_V = h_blob_lens[1] + h_blob_lens[3] + special_V;
    const size_t compressed_file = sizeof(CucpszHeader) + land_bytes +
                                   compressed_U + compressed_V;
    printf("COMPUTE_RATIO\n");
    printf("U compression ratio: %f\n", (double)original_field_bytes / compressed_U);
    printf("V compression ratio: %f\n", (double)original_field_bytes / compressed_V);
    printf("Overall compression ratio: %f\n\n",
           (double)(2 * original_field_bytes) / compressed_file);

    for (auto& blob : h_blobs) delete[] blob;
    delete[] h_ot_idx_U;
    delete[] h_ot_idx_V;
    delete[] h_ot_val_U;
    delete[] h_ot_val_V;
    delete[] h_zeroeb_mask_U;
    delete[] h_zeroeb_mask_V;
    delete[] h_zeroeb_val_U;
    delete[] h_zeroeb_val_V;
    delete[] h_land;
    return write_seconds;
}


// Runs one full untimed compression on a tiny synthetic field before the
// real, timed compression. This absorbs CUDA context init, kernel/module
// JIT, and GPU clock ramp-up so GPU_RESIDENT_E2E reflects steady-state
// throughput instead of first-launch cold start.
static double warmup_offline_compress(CucpszCodec codec, CucpszExtraCodec extra_codec)
{
    using WarmClock = std::chrono::steady_clock;
    const auto warm_start = WarmClock::now();
    constexpr size_t warm_r1 = 64, warm_r2 = 64;
    constexpr size_t warm_n = warm_r1 * warm_r2;
    std::vector<float> h_u(warm_n), h_v(warm_n);
    for (size_t i = 0; i < warm_n; ++i) {
        h_u[i] = 1.0f + 0.5f * sinf(static_cast<float>(i) * 0.037f);
        h_v[i] = 1.0f + 0.5f * cosf(static_cast<float>(i) * 0.053f);
    }

    OtData ot_U, ot_V;
    allocOtData(ot_U, warm_n);
    allocOtData(ot_V, warm_n);
    uint16_t *eq_U = nullptr, *eq_V = nullptr;
    uint8_t *eq_dEb = nullptr;
    cudaMalloc(&eq_U, warm_n * sizeof(uint16_t));
    cudaMalloc(&eq_V, warm_n * sizeof(uint16_t));
    cudaMalloc(&eq_dEb, warm_n * sizeof(uint8_t));
    {
        CpCompressionWorkspace2D workspace(warm_r1, warm_r2, codec, extra_codec);
        cudaMemcpy(workspace.dU, h_u.data(), warm_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(workspace.dV, h_v.data(), warm_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        CpCompressedDeviceResult2D device_result;
        CpCompressDebugOptions debug_options;
        sz_compress_cp_preserve_2d_offline_gpu(
            workspace.dU, workspace.dV,
            eq_U, eq_V, eq_dEb, warm_r1, warm_r2, 0.1f,
            ot_U.val, ot_U.idx, ot_U.num,
            ot_V.val, ot_V.idx, ot_V.num,
            workspace, device_result, codec, debug_options);
        cudaDeviceSynchronize();
    }
    cudaFree(eq_dEb);
    cudaFree(eq_V);
    cudaFree(eq_U);
    freeOtData(ot_V);
    freeOtData(ot_U);
    return std::chrono::duration<double>(WarmClock::now() - warm_start).count();
}

int main(int argc, char ** argv){
    if (argc < 6 || argc > 8) {
        fprintf(stderr,
                "Usage: %s U.bin V.bin r1 r2 max_relative_eb [hf|ans] [zstd|lz4]\n",
                argv[0]);
        return 1;
    }
    // "zstd"/"lz4" is a trailing keyword: strip it off the end (if present)
    // before parsing the fixed-position codec argument.
    CucpszExtraCodec extra_codec = CucpszExtraCodec::None;
    if (parse_cucpsz_extra_codec(argv[argc - 1], extra_codec)) --argc;
    if (argc != 6 && argc != 7) {
        fprintf(stderr,
                "Usage: %s U.bin V.bin r1 r2 max_relative_eb [hf|ans] [zstd|lz4]\n",
                argv[0]);
        return 1;
    }

    CucpszCodec codec = CucpszCodec::Huffman;
    if (argc == 7 && !parse_cucpsz_codec(argv[6], codec)) {
        fprintf(stderr, "Invalid codec '%s'; expected 'hf' or 'ans'\n", argv[6]);
        return 1;
    }

    printf("=== GPU warmup (untimed, synthetic 64x64 field) ===\n");
    const double warmup_seconds = warmup_offline_compress(codec, extra_codec);
    printf("=== warmup done: %.6f s ===\n\n", warmup_seconds);

    const size_t r1 = strtoull(argv[3], nullptr, 10);
    const size_t r2 = strtoull(argv[4], nullptr, 10);
    const float max_eb = strtof(argv[5], nullptr);
    if (r1 == 0 || r2 == 0 || r1 > SIZE_MAX / r2) {
        fprintf(stderr, "Invalid dimensions: %s x %s\n", argv[3], argv[4]);
        return 1;
    }

    const size_t expected_elements = r1 * r2;
    using IoClock = std::chrono::steady_clock;
    size_t u_elements = 0, v_elements = 0;
    auto read_start = IoClock::now();
    float * U = readfile<float>(argv[1], u_elements);
    auto read_u_done = IoClock::now();
    float * V = readfile<float>(argv[2], v_elements);
    auto read_v_done = IoClock::now();
    const double read_u_seconds =
        std::chrono::duration<double>(read_u_done - read_start).count();
    const double read_v_seconds =
        std::chrono::duration<double>(read_v_done - read_u_done).count();
    if (!U || !V || u_elements != expected_elements || v_elements != expected_elements) {
        fprintf(stderr,
            "Input size mismatch: expected %zu floats, U has %zu, V has %zu\n",
            expected_elements, u_elements, v_elements);
        free(U);
        free(V);
        return 1;
    }

    CpCompressDebugOptions debug_options;

    cout << "start Compression (codec=" << cucpsz_codec_name(codec)
         << ", extra=" << cucpsz_extra_codec_name(extra_codec) << ")\n";

    OtData ot_U;
    allocOtData(ot_U, expected_elements);
    OtData ot_V;
    allocOtData(ot_V, expected_elements);
    uint16_t *eq_U, *eq_V;
    cudaMalloc(&eq_U, expected_elements * sizeof(uint16_t));
    cudaMalloc(&eq_V, expected_elements * sizeof(uint16_t));
    uint8_t *eq_dEb;
    cudaMalloc(&eq_dEb, expected_elements * sizeof(uint8_t));

    string cucpsz_fname = string(argv[1]) + ".cucpsz";
    double file_write_seconds = 0.0;

    double input_h2d_seconds = -1.0;
    double result_d2h_seconds = -1.0;
    try {
        CpCompressionWorkspace2D workspace(r1, r2, codec, extra_codec);

        auto h2d_start = IoClock::now();
        cp_cuda_check(cudaMemcpy(
                          workspace.dU, U, expected_elements * sizeof(float),
                          cudaMemcpyHostToDevice),
                      "copy U to GPU");
        cp_cuda_check(cudaMemcpy(
                          workspace.dV, V, expected_elements * sizeof(float),
                          cudaMemcpyHostToDevice),
                      "copy V to GPU");
        cp_cuda_check(cudaDeviceSynchronize(), "finish input preparation");
        input_h2d_seconds =
            std::chrono::duration<double>(IoClock::now() - h2d_start).count();

        // Host input is no longer part of the timed or output phases.
        free(U);
        free(V);
        U = V = nullptr;

        CpCompressedDeviceResult2D device_result;
        cp_cuda_check(cudaEventRecord(workspace.e2e_start), "record E2E start");
        auto resident_start = IoClock::now();
        sz_compress_cp_preserve_2d_offline_gpu(
            workspace.dU, workspace.dV,
            eq_U, eq_V, eq_dEb, r1, r2, max_eb,
            ot_U.val, ot_U.idx, ot_U.num,
            ot_V.val, ot_V.idx, ot_V.num,
            workspace, device_result, codec, debug_options);
        cp_cuda_check(cudaEventRecord(workspace.e2e_stop), "record E2E stop");
        cp_cuda_check(cudaEventSynchronize(workspace.e2e_stop), "finish GPU-resident compression");
        const double resident_wall_ms =
            std::chrono::duration<double, std::milli>(
                IoClock::now() - resident_start).count();
        float resident_event_ms = 0.0f;
        cp_cuda_check(cudaEventElapsedTime(
                          &resident_event_ms,
                          workspace.e2e_start, workspace.e2e_stop),
                      "measure GPU-resident compression");
        const double input_gib =
            expected_elements * 2.0 * sizeof(float) /
            (1024.0 * 1024.0 * 1024.0);
        printf("GPU_RESIDENT_E2E (warmed up with RANDOM dataset)\n");
        printf("  boundary   : device inputs/workspace ready -> compressed device segments ready\n");
        printf("  wall       : %8.3f ms  (%.2f GiB/s)\n",
               resident_wall_ms, input_gib / (resident_wall_ms / 1000.0));
        printf("  CUDA event : %8.3f ms  (same device-ready boundary)\n\n",
               resident_event_ms);

        file_write_seconds = download_and_write_cucpsz(
            cucpsz_fname.c_str(), device_result, &result_d2h_seconds);
    }
    catch (const std::exception& error) {
        fprintf(stderr, "Compression failed: %s\n", error.what());
        free(U);
        free(V);
        freeOtData(ot_U);
        freeOtData(ot_V);
        cudaFree(eq_U);
        cudaFree(eq_V);
        cudaFree(eq_dEb);
        return 1;
    }

    free(U);
    free(V);
    freeOtData(ot_U);
    freeOtData(ot_V);
    cudaFree(eq_U);
    cudaFree(eq_V);
    cudaFree(eq_dEb);
    if (input_h2d_seconds >= 0.0 || result_d2h_seconds >= 0.0) {
        printf("GPU_TRANSFER_TIME (excluded from GPU_RESIDENT_E2E)\n");
        if (input_h2d_seconds >= 0.0) {
            printf("  input H2D : %.6f s\n", input_h2d_seconds);
        }
        if (result_d2h_seconds >= 0.0) {
            printf("  result D2H: %.6f s\n", result_d2h_seconds);
        }
        printf("\n");
    }
    printf("FILE_IO_TIME\n");
    printf("  read_U : %.6f s\n", read_u_seconds);
    printf("  read_V : %.6f s\n", read_v_seconds);
    printf("  read   : %.6f s\n", read_u_seconds + read_v_seconds);
    if (file_write_seconds >= 0.0) {
        printf("  write  : %.6f s\n", file_write_seconds);
        printf("  total  : %.6f s\n", read_u_seconds + read_v_seconds + file_write_seconds);
    }
    else {
        printf("  write  : failed\n");
    }
    return 0;
}
