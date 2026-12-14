# The Arrow language

Arrow is a small programming language made for fun. It has an interpreter written in Python and a compiler written in Arrow itself, which makes native programs through LLVM. A sample:
```arrow
fn fib(n: int): int {
    if (n <= 0) {
        return 0;
    } else if (n = 1) {
        return 1;
    }

    var nums <- [0, 1];
    var i <- 2;
    while (i <= n) {
        push(nums, nums[i - 1] + nums[i - 2]);
        i <- i + 1;
    }
    return nums[n];
}

var x: int <- fib(6);
print(x);                               // 8
```
`<-` assigns to a variable, and that is where the name of the language comes from.

## Running a program
There are three ways.

1. **The interpreter**, `lang.py`, written in Python. It is the reference: a compiled program must print what the interpreter prints.
    ```
    python lang.py program.arrow
    ```
2. **The compiler written in Arrow**: `compiler.arrow` and the files of `compiler/`. This is the one to use. It writes LLVM IR as text in a `.ll` file and calls clang, which optimizes the IR and makes the executable. The `.ll` file is deleted afterwards; `--keep-ll` keeps it.

    The interpreter can run the compiler:
    ```
    python lang.py compiler.arrow program.arrow
    ./program
    ```
    The executable is written next to the source, under its name without `.arrow`; `-o NAME` gives it another name.

    The compiler can also compile itself, and that is how to get a native compiler:
    ```
    python lang.py compiler.arrow compiler.arrow -o arrow1
    ./arrow1 compiler.arrow -o arrow2
    ./arrow2 program.arrow
    ./program
    ```
    `python tools/chain.py` does the same and checks it: the interpreter builds a first compiler, the first builds a second, and the second builds a third. The second and the third must be the same file, byte for byte: the compiler is a fixed point, compiling it once more changes nothing. That one is left in `arrow2`. It takes a few minutes, nearly all of them for the first compiler. With a compiler already built, `python tools/chain.py --seed ./arrow2` takes about a minute.

    On Windows the executables end in `.exe`: `-o arrow1.exe`, `.\arrow1.exe`, `program.exe`.

    `arrow` (Linux) and `arrow.exe` (Windows) at the root of the repository are builds of the compiler. They can be older than the sources; as long as one of them is recent enough to compile the sources, `python tools/chain.py --seed ./arrow` builds a current compiler from it.
3. **The first compiler**, `compiler.py`, written in Python with llvmlite. It served to test the compiler written in Arrow and is no longer kept up: it stopped at an early version of the language and knows nothing of `match`, type declarations, `none` or imports.
    ```
    python compiler.py program.arrow -o program
    python compiler.py program.arrow
    ```
    The second command runs the program with LLVM's just-in-time compiler.

## Dependencies
- Python 3.10+
- Clang 15+
- llvmlite, for `compiler.py` only

## Tests
Every file of `examples/` is a test: it runs on the interpreter and as a compiled program, and both must print the same. A comment at the top of a test says what is expected of it (`// EXPECT: ok`, `runtime_fail`, `type_fail`, ...), `//OUT:` lines pin what it prints and `//ERR:` lines a message. `examples/modules/` holds the files that the tests import.
```
python run_tests.py                              # every test, compiled by the compiler that the interpreter runs
python run_tests.py --compiler ./arrow2          # compiled by the native compiler: much faster
python run_tests.py --native-compiler ./arrow2   # compiled by both, which must agree
python run_tests.py closure                      # the tests with "closure" in their name
```
At present all the tests pass.

## The language
The language has few features for now, and more will come.
### Variables and types
`var` declares a variable. Its type is the type of its first value, or the type written after its name, and it stays the same for the life of the variable. An assignment has no `var` and no type.
```arrow
var count <- 42;                        // int
var price <- 9.5;                       // float
var name <- "arrow";                    // str
var ready <- true;                      // bool
var point <- {x: 3, y: 4};              // struct
var primes <- [2, 3, 5];                // array
var next <- (n: int) => n + 1;          // function

var total: int <- 0;
var words: [str] <- ["alpha", "bravo"];
var origin: {x: int, y: int} <- {x: 0, y: 0};

count <- count + 1;
print(count);                           // 43
print(next(count));                     // 44
// count <- "many";                     // type error: cannot assign str to 'count' of type int
```
The types are `int`, `float`, `bool`, `str`, arrays (`[int]`), structs (`{x: int}`), functions (`(int) => int`), pointers (`ptr<int>`), unions (`int | str`), `none` and `any`. Annotations are optional. A parameter without a type is `any`: it takes every value, and what is done with it is checked when the program runs.
```arrow
fn size(x) {
    return len(x);
}
print(size("ab"));                      // 2
print(size([1, 2, 3]));                 // 3
// print(size(5));                      // Error: expected array in any, got int
```
The compiler checks the types before the program runs: a type error stops the compilation, with the file, the line and a message. The interpreter has no such check: it finds a value of the wrong type when the statement runs. An error while the program runs (an index out of bounds, an integer division by zero, a field that is not there, a wrong value in an `any`) prints a message and ends the program with status 1, natively as on the interpreter.

### Functions
```arrow
fn add(a: int, b: int): int {
    return a + b;
}
var square <- (x: int) => x * x;
fn apply(f, x) {
    return f(x);
}
print(add(2, 3));                       // 5
print(apply(square, 7));                // 49
```
An arrow function sees the variables around it, and assigns to them:
```arrow
fn make_counter() {
    var n <- 0;
    return () => {
        n <- n + 1;
        return n;
    };
}
var tick <- make_counter();
tick();
print(tick());                          // 2
```

### Statements
```arrow
var n <- 3;
var size <- "small";
if (n > 10) {
    size <- "big";
} else if (n > 2) {
    size <- "medium";
}
print(size);                            // medium

while (n > 0) {
    n <- n - 1;
}
print(n);                               // 0

var letters <- [];
for (c in "abc") {
    push(letters, c);
}
print(letters);                         // ["a", "b", "c"]

var sum <- 0;
for (v in [1, 2, 3]) {
    sum <- sum + v;
}
print(sum);                             // 6
```
A condition is always a `bool`: write `if (n != 0)` or `if (len(xs) > 0)`, not `if (n)`.

### Arrays, strings and structs
```arrow
var xs <- [10, 20];
push(xs, 30);
print(len(xs));                         // 3
print(pop(xs));                         // 30
print(xs + [99]);                       // [10, 20, 99]

var s <- "arrow";
print(len(s));                          // 5
print(s[0]);                            // a
print(substring(s, 1, 3));              // rr
print(char_code("a"));                  // 97
print(from_char_code(98));              // b
print("n = " + 5);                      // n = 5

var p <- {x: 1, y: 2};
p.x <- 10;
print(p);                               // {x: 10, y: 2}
print(keys(p));                         // ["x", "y"]
```
The other builtin functions are `char_at`, `str_len`, `int`, `float`, `read_file`, `write_file`, `append_file`, `file_exists`, `input`, `args`, `exec_cmd` and `exit`.

### Floats
A literal with a decimal point is a `float`. An `int` and a `float` do not mix, and nothing converts by itself: `float(n)` and `int(x)` convert, and `int(x)` drops the fraction.
```arrow
var half <- 10.0 / 4.0;
var n <- 10;
print(half);                            // 2.5
print(float(n) / 3.0);                  // 3.3333333333333335
print(int(2.75) + 1);                   // 3
print(7 / 2);                           // 3
// print(1 + 1.5);                      // type error: int and float

var fs: [float] <- [0.5, 1.5, 2.5];
print(fs[1]);                           // 1.5
```
A float prints like Python's `repr`: the shortest decimal that reads back to the same value, with `.0` at the end of a whole one.

### Unions, `match` and `none`
A union type `A | B` takes a value of either type. `match` tells them apart, and the compiler checks that every member is covered, by an arm with its type or by the arm `_`, which comes last. An arm with a literal such as `42` does not count for that.
```arrow
fn describe(v: int | str | bool) {
    match (v) {
        42  => { print("the number 42"); }
        int => { print("another int"); }
        _   => { print(v); }
    }
}
describe(42);                           // the number 42
describe(7);                            // another int
describe("hello");                      // hello
describe(true);                         // true
```
`match` is also an expression, and an arm can name the value that it takes:
```arrow
fn find(xs: [str], wanted: str): int | none {
    var i <- 0;
    while (i < len(xs)) {
        if (xs[i] = wanted) { return i; }
        i <- i + 1;
    }
    return none;
}
fn show(found: int | none): str {
    return match (found) {
        i: int => "at " + i,
        none => "not there"
    };
}
print(show(find(["a", "b"], "b")));     // at 1
print(show(find(["a", "b"], "z")));     // not there
```
Nothing is `none` unless its type says so, as `int | none` does here.

### Type aliases and generics
`type Name <- Type;` names a type. Types are compared by what they are made of, so an alias and the type it names are the same type. A `type` and a `fn` can take type parameters.
```arrow
type Point <- {x: int, y: int};
type Shape <- {radius: int} | {side: int};
type Pair<A, B> <- {first: A, second: B};

fn first<T>(xs: [T]): T {
    return xs[0];
}

var p: Point <- {x: 1, y: 2};
var pair: Pair<int, str> <- {first: 1, second: "one"};
print(p.x);                             // 1
print(pair.second);                     // one
print(first(["a", "b"]));               // a
```
A type name that is not declared is an error before the program starts, on the interpreter too.

### Pointers
`&x` is a pointer to the variable `x`. Through a pointer `p`, `*p` reads the variable and `*p <- v;` assigns it. The type of a pointer is `ptr<T>`, where `T` is the type of the variable.
```arrow
fn bump(p: ptr<int>) {
    *p <- *p + 1;
}
var count <- 1;
var p <- &count;                        // ptr<int>
bump(p);
bump(&count);
*p <- *p * 10;
print(count);                           // 30
print(p = &count);                      // true
print(p);                               // <ptr>
// *p <- "many";                        // type error: type mismatch: pointer target is int but assigned str
```
`&` takes the name of a variable and nothing else, and a variable lives for as long as a pointer to it does: a function can return a pointer to one of its own variables. A field or an element is reached through `(*p)`.
```arrow
type Point <- {x: int, y: int};
fn new_counter(): ptr<int> {
    var n <- 0;
    return &n;
}
fn swap<T>(a: ptr<T>, b: ptr<T>) {
    var kept <- *a;
    *a <- *b;
    *b <- kept;
}

var c <- new_counter();
*c <- *c + 1;
print(*c);                              // 1

var left <- "left";
var right <- "right";
swap(&left, &right);
print(left + " " + right);              // right left

var pt: Point <- {x: 1, y: 2};
var pp <- &pt;
(*pp).x <- 5;
print(pt.x + (*pp).y);                  // 7
```
Two pointers are equal when they point to the same variable; they have no order and no arithmetic. There is no null pointer: a pointer that may be missing is a `ptr<int> | none`. A pointer goes into an `any` like every value, and on the way back the program checks what it points to.
```arrow
fn positive(p: ptr<int>): ptr<int> | none {
    if (*p > 0) { return p; }
    return none;
}
fn reset(found: ptr<int> | none): str {
    match (found) {
        p: ptr<int> => { *p <- 0; return "reset"; }
        none => { }
    }
    return "left alone";
}
var n <- 5;
var m <- -5;
print(reset(positive(&n)));             // reset
print(reset(positive(&m)));             // left alone
print(n + m);                           // -5

var held: any <- &n;
*held <- 7;
var back: ptr<int> <- held;
print(*back);                           // 7
// var wrong: ptr<str> <- held;         // Error: expected ptr<str> in any, got ptr<int>
```

### Modules and imports
A file imports another with `import "path";`, without the `.arrow`. The functions, variables and types at the top level of the imported file are then reached through a namespace, which is the name of the file unless `as` gives another. An import can also list the names it wants.
```arrow
import "examples/modules/mathlib" as m;
import "std/math" {abs, max};

print(m.square(7));                     // 49
print(m.cube(3));                       // 27
print(abs(-5));                         // 5
print(max(3, 8));                       // 8
```
A path is looked up next to the file that imports, then next to the compiler, which is where `std/` is: that is why `import "std/math"` works from anywhere.

### Standard library
The standard library is written in Arrow, in `std/`: `std/math` (`abs`, `min`, `max`), `std/result` (the type `Result<T>`, which is `Ok<T> | Err`, with `is_ok`, `unwrap_or`, `map` and `and_then`) and `std/fs` (`read`, `write` and `append`, which give a `Result`).
```arrow
import "std/fs" as fs;
import "std/result" {is_ok, unwrap_or};

print(is_ok(fs.write("note.txt", "hello")));                // true
print(unwrap_or(fs.read("note.txt"), "nothing"));           // hello
print(unwrap_or(fs.read("no_such_file.txt"), "nothing"));   // nothing
```
The builtin `read_file` gives a `str | none`, and `write_file` and `append_file` a `bool`. `input()` reads a line of the standard input, and `input("> ")` writes a prompt first, as in Python.

### Examples
The tests of `examples/` are also the largest set of examples of the language.

### What is missing
Several features are still to add: there are no dictionaries, no dates and no objects yet (not sure that I will add objects). Calls to C are what I plan next.

## In the repository
| | |
|---|---|
| `lang.py` | the interpreter |
| `compiler.arrow`, `compiler/` | the compiler written in Arrow: the main file and its 15 modules |
| `std/` | the standard library |
| `examples/` | the tests, and in `examples/modules/` the files that they import |
| `run_tests.py` | runs the tests |
| `tools/` | `chain.py` builds the native compiler, `readme_examples.py` runs the examples of this file, and the others serve the work on the compiler: each says what it does at its top |
| `bench/` | five small programs, each in Arrow, C and Python, for `tools/bench.py` |
| `compiler.py` | the first compiler |
| `arrow`, `arrow.exe` | builds of the compiler for Linux and Windows |
