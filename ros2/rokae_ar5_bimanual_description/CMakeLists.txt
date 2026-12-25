cmake_minimum_required(VERSION 3.8)
project(rokae_ar5_bimanual_description)
find_package(ament_cmake REQUIRED)
install(DIRECTORY urdf launch rviz DESTINATION share/${PROJECT_NAME})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../assets/meshes/
        DESTINATION share/${PROJECT_NAME}/meshes)
ament_package()
