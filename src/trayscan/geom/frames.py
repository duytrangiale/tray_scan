"""Named coordinate frames for TRAYSCAN and a tiny transform tree.

Frames in this project: world, lidar, cam, tray, body.
"""

from collections import deque

from .transform import Transform


class TransformTree:
    def __init__(self) -> None:
        """A tree of named coordinate frames, with known transforms between
        directly-connected frames.  Can resolve transforms between any two
        frames in the tree.
        """
        # Step 1: pick the data structure. You need to store, for a pair
        #   of frames (p, q), "I have T_p_q available" -- and you'll want
        #   to look that up by BOTH p and q later, so a dict of dicts is
        #   the natural fit: self._edges[p][q] == T_p_q.
        #   Type it as dict[str, dict[str, Transform]].
        # Step 2: initialize it empty. Frames get added lazily as
        #   add_edge() is called -- you don't need to know the full set
        #   of frame names up front.
        self._edges: dict[str, dict[str, Transform]] = {}


    def add_edge(self, frame_a: str, frame_b: str, t_a_b: Transform) -> None:
        """Register a known transform between two directly-connected frames."""
        # You're handed T_a_b (from frame_b to frame_a). Store BOTH
        # directions now, so every future lookup in resolve() is uniform
        # -- it should never have to ask "was this registered forwards or
        # backwards?"
        #
        # Step 1: make sure frame_a has an entry in self._edges. Either
        #   check "if frame_a not in self._edges: self._edges[frame_a] = {}"
        #   or use self._edges.setdefault(frame_a, {}) -- same result.
        # Step 2: store self._edges[frame_a][frame_b] = t_a_b.
        # Step 3: do the same two things for the reverse direction: make
        #   sure frame_b has an entry, then store
        #   self._edges[frame_b][frame_a] = the INVERSE of t_a_b.
        #   (Transform already has a method for that -- you wrote it.)
        if frame_a not in self._edges:
            self._edges[frame_a] = {}
        self._edges[frame_a][frame_b] = t_a_b

        if frame_b not in self._edges:
            self._edges[frame_b] = {}
        self._edges[frame_b][frame_a] = t_a_b.inverse()

    def resolve(self, frame_a: str, frame_b: str) -> Transform:
        """Return T_a_b, composing across intermediate frames if there's no
        direct edge, and inverting an edge if you only have it backwards.
        Raise clearly if no path exists -- don't return a wrong answer.
        """
        # This method has two separate jobs. Keep them as two mental
        # steps even if you write them as one function -- or better,
        # pull step 1 out into its own private helper (e.g. _find_path)
        # so you can test path-finding and composition-order separately.

        # --- Step 0: trivial case ---
        # If frame_a == frame_b there's nothing to resolve. Return
        # Transform.identity() immediately and skip everything below.
        if frame_a == frame_b:
            return Transform.identity() 
        
        # --- Step 1: breadth-first search from frame_b to frame_a ---
        # You need:
        #   - a FIFO queue of frames to visit, starting with frame_b
        #     (collections.deque is the natural choice)
        queue = deque([frame_b])
        
        #   - a "visited" set, so you never revisit a frame -- this is
        #     also what stops an infinite loop if the graph has a cycle
        visited = {frame_b}
                
        #   - a way to reconstruct the path once frame_a is reached: the
        #     standard trick is a "parent" dict. The first time you reach
        #     some neighbour from some current frame, record
        parent = {}
        while queue:
            current = queue.popleft()
            if current == frame_a:
                break

            for neighbor in self._edges.get(current, {}):
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = current
                    queue.append(neighbor)
        else:
            raise ValueError(f"No path from {frame_b} to {frame_a}")

        # Reconstruct the path
        path = [frame_a]
        while path[-1] != frame_b:
            path.append(parent[path[-1]])
        path.reverse()

        # Compose the transforms along the path. Each hop must be
        # right-multiplied onto the accumulator, not left-multiplied:
        # T_(fn,f0) = T_(fn,f_{n-1}) @ T_(f_{n-1},f_{n-2}) @ ... @ T_(f1,f0).
        # Left-multiplying instead is invisible on the very first hop
        # (identity @ hop == hop @ identity), which is exactly why a
        # single-hop test can't catch this -- it only shows up from the
        # second hop onward.
        result = Transform.identity()
        for i in range(len(path) - 1, 0, -1):
            result = result @ self._edges[path[i]][path[i - 1]]
        return result
