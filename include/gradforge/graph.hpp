#pragma once

#include <cstddef>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

// Graph algorithms shared by the scalar engine (Node) and the tensor engine (VarNode). `N` needs
// a `children` array of std::shared_ptr<N>, with null entries for unused slots.
namespace gradforge::detail {

// Post-order DFS: a node is emitted only after everything it depends on. Reversed, every node
// comes after all of its consumers, so its gradient is complete before it is propagated.
// The stack is explicit because graph depth is data-dependent and the call stack is not.
template <typename N>
[[nodiscard]] std::vector<N*> topological_order(N* root) {
    struct Frame {
        N* node;
        std::size_t next_child;
    };
    std::vector<N*> order;
    std::unordered_set<const N*> visited{root};
    std::vector<Frame> stack{{root, 0}};

    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.next_child == top.node->children.size()) {
            order.push_back(top.node);
            stack.pop_back();
            continue;
        }
        N* child = top.node->children[top.next_child++].get();
        // push_back may reallocate and invalidate `top`, so it has to come last.
        if (child != nullptr && visited.insert(child).second) {
            stack.push_back({child, 0});
        }
    }
    return order;
}

// For use in ~N. The default destructor would recurse once per graph level (node -> shared_ptr
// -> node ...) and overflow the stack on deep graphs. Detaching children first keeps every nested
// destructor call trivial.
template <typename N>
void release_children(N& root) {
    std::vector<std::shared_ptr<N>> pending;
    const auto detach = [&pending](N& node) {
        for (auto& child : node.children) {
            if (child) {
                pending.push_back(std::move(child));
            }
        }
    };
    detach(root);
    while (!pending.empty()) {
        const std::shared_ptr<N> node = std::move(pending.back());
        pending.pop_back();
        // Sole owner means it dies at the end of this iteration; otherwise someone still needs
        // its children.
        if (node.use_count() == 1) {
            detach(*node);
        }
    }
}

}  // namespace gradforge::detail
