if(NOT DEFINED CONVERTER)
    message(FATAL_ERROR "CONVERTER is required")
endif()

file(READ "${CONVERTER}" converter_source)
string(REGEX MATCHALL
    "parser\\.add_argument\\([ \t\r\n]*\"--[A-Za-z0-9-]+\""
    option_registrations
    "${converter_source}"
)

if(NOT option_registrations)
    message(FATAL_ERROR "No long-form converter options were found")
endif()

set(seen_options)
foreach(registration IN LISTS option_registrations)
    string(REGEX MATCH "\"--[A-Za-z0-9-]+\"" quoted_option "${registration}")
    string(REPLACE "\"" "" option "${quoted_option}")
    list(FIND seen_options "${option}" option_index)
    if(NOT option_index EQUAL -1)
        message(FATAL_ERROR "Duplicate converter option: ${option}")
    endif()
    list(APPEND seen_options "${option}")
endforeach()
