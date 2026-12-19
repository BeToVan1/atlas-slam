file(STRINGS wall.ply lines)
list(LENGTH lines count)
# Seven header lines precede 160 samples per row.
list(GET lines 2 header)
list(GET lines 7 corner)
list(GET lines 9687 center)
list(GET lines 9712 right)
if(NOT count EQUAL 19207 OR NOT header STREQUAL "element vertex 19200"
   OR NOT corner STREQUAL "-1.6 1.2 2" OR NOT center STREQUAL "0 0 2"
   OR NOT right STREQUAL "0.5 0 2")
    message(FATAL_ERROR "Unexpected wall size or coordinates")
endif()
