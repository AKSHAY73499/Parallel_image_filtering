cmake_minimum_required(VERSION 3.16)
project(mpi_parallel_image_filter C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)

add_executable(pfilter pfilter.c)
target_link_libraries(pfilter PRIVATE MPI::MPI_C)
if(UNIX)
    target_link_libraries(pfilter PRIVATE m)
endif()

add_executable(seq_filter seq_filter.c)
if(UNIX)
    target_link_libraries(seq_filter PRIVATE m)
endif()
